# =============================================================================
# app_gestor.py — Interface de chat do gestor hospitalar
# =============================================================================
# LLM: endpoint OpenAI-compatível (Ollama / vLLM) via ChatOpenAI
#
# Instalação:
#   pip install streamlit langchain-openai kuzu
#
# Execução:
#   streamlit run app_gestor.py
# =============================================================================

import re
import streamlit as st
import kuzu
import pandas as pd

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Tenta importar config.py local; usa defaults se não existir
try:
    import config as _cfg
    DEFAULT_HOST  = _cfg.LLM_HOST
    DEFAULT_MODEL = _cfg.LLM_MODEL
    DEFAULT_DB    = _cfg.KUZU_DB_PATH
except ImportError:
    DEFAULT_HOST  = "http://localhost:11434"
    DEFAULT_MODEL = "qwen3:4b"
    DEFAULT_DB    = "kg_sih_db"

# ─── Schema injetado nos prompts ──────────────────────────────────────────────

SCHEMA = """
Nós:
  Hospital       (cnes, cgc_hosp, cnpj_mant, complex, financ, natureza, nat_jur)
  Municipio      (cod_ibge, uf)
  Internacao     (n_aih, ano_cmpt, mes_cmpt, dt_inter, dt_saida, dias_perm,
                  morte, val_tot, val_uti, qt_diarias, proc_solic, proc_rea, marca_uti)
  Paciente       (paciente_id, nasc, sexo, raca_cor, etnia, nacional, munic_res)
  Diagnostico    (cid)
  Procedimento   (codigo, tipo)
  AtoProfissional(ato_id, sp_naih, sp_procrea, sp_atoprof, sp_tp_ato,
                  sp_qtd_ato, sp_valato, sp_pf_cbo, ano, mes)
  AIHRejeitada   (n_aih_rej, cnes, dt_inter, dt_saida, diag_princ, ano, mes)
  Erro           (co_erro)

Arestas:
  (Hospital)-[:REALIZOU]->(Internacao)
  (Hospital)-[:LOCALIZADO_EM]->(Municipio)
  (Internacao)-[:DE_PACIENTE]->(Paciente)
  (Internacao)-[:TEM_DX_PRINCIPAL]->(Diagnostico)
  (Internacao)-[:TEM_DX_SECUNDARIO]->(Diagnostico)
  (Internacao)-[:SOLICITOU_PROC]->(Procedimento)
  (Internacao)-[:REALIZOU_PROC]->(Procedimento)
  (Internacao)-[:GERA_ATO]->(AtoProfissional)
  (AIHRejeitada)-[:SUBMETIDA_POR]->(Hospital)
  (AIHRejeitada)-[:TEM_ERRO]->(Erro)
  (Paciente)-[:RESIDE_EM]->(Municipio)
""".strip()

EXEMPLOS = [
    "Qual a taxa de mortalidade por diagnóstico principal?",
    "Quais diagnósticos são mais frequentes nas internações?",
    "Quantas AIHs foram rejeitadas e quais os erros mais comuns?",
    "Distribuição de internações por raça/cor do paciente",
    "Valor médio das internações com UTI vs sem UTI",
    "Quais procedimentos são mais realizados?",
    "Quantos atos profissionais foram registrados na tabela SP?",
    "Óbitos por mês — há sazonalidade?",
]

# ─── Prompts ──────────────────────────────────────────────────────────────────

PROMPT_GERAR = ChatPromptTemplate.from_messages([
    ("system", """Você é um especialista em Kuzu Graph DB e dados do SIH/DATASUS.

Schema do grafo:
{schema}

Regras de sintaxe Kuzu (IMPORTANTE — diferente do Neo4j):
- Use MATCH/RETURN (Cypher), NUNCA SQL (SELECT/FROM/WHERE sem MATCH)
- Use TRY_CAST(campo AS INTEGER) — nunca toInteger()
- Use TRY_CAST(campo AS DOUBLE)  — nunca toFloat()
- Filtre por ano: WHERE i.ano_cmpt = 2023
- morte=1 é óbito; morte=0 é alta
- val_tot em reais (BRL)
- marca_uti: '00' = sem UTI; qualquer outro valor = com UTI
- LIMIT 200 só em queries que retornam múltiplas linhas; NÃO usar em agregações

Retorne SOMENTE a query Cypher, sem markdown, sem explicação."""),
    ("human", "{question}"),
])

PROMPT_CORRIGIR = ChatPromptTemplate.from_messages([
    ("system", """Você é especialista em Kuzu Graph DB.
A query abaixo falhou. Corrija-a e retorne SOMENTE a query corrigida.

Schema:
{schema}

Erros comuns:
- Não existe toInteger() → use TRY_CAST(x AS INTEGER)
- Não existe toString() → use CAST(x AS VARCHAR)
- ROUND() exige DOUBLE: ROUND(TRY_CAST(x AS DOUBLE), 2)"""),
    ("human", "Query:\n{cypher}\n\nErro:\n{error}\n\nQuery corrigida:"),
])

PROMPT_RESPOSTA = ChatPromptTemplate.from_messages([
    ("system", """Você é assistente de gestão hospitalar e dados do SUS.
Responda em português claro e objetivo. Destaque valores relevantes.
Se não houver resultado, diga que não encontrou dados."""),
    ("human", "Pergunta: {question}\n\nResultado:\n{result}\n\nResponda:"),
])

# ─── Helpers ──────────────────────────────────────────────────────────────────

def _extract_thinking(raw: str) -> str:
    match = re.search(r"<think>(.*?)</think>", raw, re.DOTALL)
    return match.group(1).strip() if match else ""

def _clean_cypher(raw: str) -> str:
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
    raw = re.sub(r"```(?:cypher|sql)?|```", "", raw)
    return raw.strip()

def _run_cypher(conn: kuzu.Connection, query: str) -> tuple[pd.DataFrame | None, str]:
    try:
        df = conn.execute(query).get_as_df()
        return df, ""
    except Exception as exc:
        return None, str(exc)

def _llm_to_stream(chain_stream, raw_buf: list):
    """
    Generator para st.write_stream: formata <think> como texto visível
    e armazena o output bruto completo em raw_buf[0].
    """
    chunks: list[str] = []
    in_think   = False
    think_seen = False
    buf        = ""

    for chunk in chain_stream:
        chunks.append(chunk)
        buf += chunk

        while True:
            if not in_think:
                start = buf.find("<think>")
                if start == -1:
                    safe = buf[:-7] if len(buf) > 7 else ""
                    if safe:
                        yield safe
                        buf = buf[len(safe):]
                    break
                before = buf[:start]
                if before:
                    yield before
                if not think_seen:
                    yield "**🧠 Pensamento:**\n\n"
                    think_seen = True
                buf     = buf[start + len("<think>"):]
                in_think = True
            else:
                end = buf.find("</think>")
                if end == -1:
                    yield buf
                    buf = ""
                    break
                yield buf[:end]
                yield "\n\n---\n\n"
                buf      = buf[end + len("</think>"):]
                in_think = False

    if buf:
        yield buf

    raw_buf.append("".join(chunks))

def _answer_stream(chain_stream):
    """Generator que remove blocos <think> do stream da resposta final."""
    buf = ""
    in_think = False
    for chunk in chain_stream:
        buf += chunk
        while True:
            if not in_think:
                start = buf.find("<think>")
                if start == -1:
                    yield buf
                    buf = ""
                    break
                yield buf[:start]
                buf = buf[start + len("<think>"):]
                in_think = True
            else:
                end = buf.find("</think>")
                if end == -1:
                    buf = ""
                    break
                buf = buf[end + len("</think>"):]
                in_think = False
    if buf and not in_think:
        yield buf

# ─── Cache de recursos ────────────────────────────────────────────────────────

@st.cache_resource
def get_kuzu_conn(db_path: str) -> kuzu.Connection:
    return kuzu.Connection(kuzu.Database(db_path))

@st.cache_resource
def get_llm(host: str, model: str) -> ChatOpenAI:
    url = host if host.endswith("/v1") else f"{host.rstrip('/')}/v1"
    return ChatOpenAI(
        base_url=url,
        api_key="x",
        model=model,
        temperature=0.1,
        request_timeout=600,   # 10 min — modelos CPU podem ser lentos
        max_retries=1,
    )

# ─── Interface Streamlit ──────────────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title="Gestor Hospitalar · SIH/DATASUS",
        page_icon="🏥",
        layout="wide",
    )
    st.title("🏥 Gestor Hospitalar — SIH/DATASUS")
    st.caption("Perguntas em linguagem natural → Cypher → resposta analítica")

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("⚙️ Configuração")
        host        = st.text_input("Host do modelo", value=DEFAULT_HOST)
        model       = st.text_input("Modelo",          value=DEFAULT_MODEL)
        db_path     = st.text_input("Banco Kuzu",      value=DEFAULT_DB)
        show_cypher = st.toggle("Mostrar Cypher gerado",         value=True)
        show_think  = st.toggle("Mostrar pensamento do modelo",  value=True)

        st.divider()
        st.subheader("💡 Exemplos")
        for ex in EXEMPLOS:
            if st.button(ex, width='stretch', key=ex):
                st.session_state.exemplo = ex

    # ── Sessão ────────────────────────────────────────────────────────────────
    if "messages" not in st.session_state:
        st.session_state.messages = []

    llm  = get_llm(host, model)
    conn = get_kuzu_conn(db_path)

    # ── Histórico ─────────────────────────────────────────────────────────────
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if show_think and msg.get("thinking"):
                    with st.expander("🧠 Pensamento do modelo"):
                        st.markdown(msg["thinking"])
                if show_cypher and msg.get("cypher"):
                    label = "🔍 Cypher gerado"
                    if msg.get("retries", 0):
                        label += " (com correção automática)"
                    with st.expander(label):
                        st.code(msg["cypher"], language="cypher")
                if msg.get("df") is not None and not msg["df"].empty:
                    with st.expander("📊 Resultado bruto"):
                        st.dataframe(msg["df"], use_container_width=True)

    # ── Input ─────────────────────────────────────────────────────────────────
    pergunta = st.session_state.pop("exemplo", None) or st.chat_input("Sua pergunta…")
    if not pergunta:
        return

    st.session_state.messages.append({"role": "user", "content": pergunta})
    with st.chat_message("user"):
        st.markdown(pergunta)

    # ── Resposta ──────────────────────────────────────────────────────────────
    with st.chat_message("assistant"):
        try:
            cypher      = ""
            thinking    = ""
            result_df   = None
            result_str  = ""
            error       = ""
            retry_count = 0

            def _stream_collect(chain_input, label: str = "") -> str:
                raw_buf: list[str] = []
                gen = _llm_to_stream(chain_input, raw_buf)
                if show_think:
                    if label:
                        st.caption(label)
                    st.write_stream(gen)
                else:
                    for _ in gen:
                        pass
                return raw_buf[0] if raw_buf else ""

            # Fase 1: geração inicial com streaming
            progress = st.empty()
            progress.info("🔄 Gerando Cypher…")
            raw = _stream_collect(
                (PROMPT_GERAR | llm | StrOutputParser()).stream({
                    "schema": SCHEMA, "question": pergunta,
                }),
                label="🧠 Gerando Cypher:",
            )
            thinking = _extract_thinking(raw)
            cypher   = _clean_cypher(raw)

            # Loop de execução + correção
            for attempt in range(3):
                progress.info("⚡ Executando query…")
                result_df, error = _run_cypher(conn, cypher)

                if not error or attempt == 2:
                    break

                retry_count += 1
                progress.warning(f"🔧 Corrigindo Cypher (tentativa {retry_count})…")

                raw = _stream_collect(
                    (PROMPT_CORRIGIR | llm | StrOutputParser()).stream({
                        "schema": SCHEMA,
                        "cypher": cypher,
                        "error":  error,
                    })
                )
                new_think = _extract_thinking(raw)
                if new_think:
                    thinking = (thinking + "\n\n---\n" + new_think).strip()
                cypher = _clean_cypher(raw)

            if error:
                progress.error("⚠️ Erro na query")
            else:
                result_str = result_df.to_string(index=False) if not result_df.empty else "(sem resultados)"
                progress.success("✅ Query executada")

            # Cypher final
            if show_cypher and cypher:
                label = "🔍 Cypher gerado"
                if retry_count:
                    label += f" (corrigido {retry_count}x)"
                with st.expander(label):
                    st.code(cypher, language="cypher")
                    if error:
                        st.warning(f"Último erro: {error}")

            # Fase 2: resposta em streaming (sem <think> visível)
            context = result_str or f"Erro na consulta: {error}"
            answer = st.write_stream(
                _answer_stream(
                    (PROMPT_RESPOSTA | llm | StrOutputParser()).stream({
                        "question": pergunta,
                        "result":   context,
                    })
                )
            )

            # Resultado bruto
            if result_df is not None and not result_df.empty:
                with st.expander("📊 Resultado bruto"):
                    st.dataframe(result_df, use_container_width=True)

            st.session_state.messages.append({
                "role":    "assistant",
                "content": answer,
                "cypher":  cypher,
                "thinking": thinking,
                "df":      result_df,
                "retries": retry_count,
            })

        except Exception as exc:
            msg = f"Erro ao processar: {exc}"
            st.error(msg)
            st.session_state.messages.append({"role": "assistant", "content": msg})

    st.rerun()


if __name__ == "__main__":
    main()
