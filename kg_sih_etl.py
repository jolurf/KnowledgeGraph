# =============================================================================
# kg_sih_etl.py — Knowledge Graph SIH/DATASUS: Pipeline de carga
# =============================================================================
# Cria e popula um Kuzu Graph DB a partir dos parquets do SIH/DATASUS.
# Tabelas suportadas: RD (reduzida/cobranças), SP (serviços profissionais),
#                    RJ (AIHs rejeitadas), ER (erros de rejeição).
#
# Instalação:
#   pip install kuzu duckdb pandas pyarrow
#
# Uso:
#   from kg_sih_etl import KGConfig, run_etl
#   db = run_etl(KGConfig(rd_glob=".../*.parquet", ...))
# =============================================================================

import os
import logging
import tempfile
from dataclasses import dataclass
from glob import glob
from pathlib import Path

# Tenta importar config.py local; usa defaults se não existir
try:
    import config as _cfg
    _DEFAULT_DB   = _cfg.KUZU_DB_PATH
    _DEFAULT_RD   = _cfg.RD_GLOB
    _DEFAULT_SP   = _cfg.SP_GLOB
    _DEFAULT_RJ   = _cfg.RJ_GLOB
    _DEFAULT_ER   = _cfg.ER_GLOB
except ImportError:
    _DEFAULT_DB   = "kg_sih_db"
    _DEFAULT_RD   = "data/C50/RD*.parquet"
    _DEFAULT_SP   = "data/C50/SP*.parquet"
    _DEFAULT_RJ   = "data/C50/RJ*.parquet"
    _DEFAULT_ER   = "data/C50/ER*.parquet"

import duckdb
import kuzu
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("kg_sih")


# ─── Configuração ─────────────────────────────────────────────────────────────

@dataclass
class KGConfig:
    """Caminhos dos parquets e opções do pipeline."""
    kuzu_db_path : str  = _DEFAULT_DB
    rd_glob      : str  = _DEFAULT_RD
    sp_glob      : str  = _DEFAULT_SP
    rj_glob      : str  = _DEFAULT_RJ
    er_glob      : str  = _DEFAULT_ER
    recreate_db  : bool = False   # True → apaga banco existente e recria do zero


# ─── DDL — schema do grafo ────────────────────────────────────────────────────
# Nós (9 tipos) e Arestas (11 relações).
# PRIMARY KEYs escolhidas para identificar unicamente cada entidade.

_NODE_DDL = [
    """CREATE NODE TABLE IF NOT EXISTS Hospital(
        cnes       STRING,
        cgc_hosp   STRING,
        cnpj_mant  STRING,
        complex    STRING,
        financ     STRING,
        natureza   STRING,
        nat_jur    STRING,
        PRIMARY KEY (cnes)
    )""",
    """CREATE NODE TABLE IF NOT EXISTS Municipio(
        cod_ibge   STRING,
        uf         STRING,
        PRIMARY KEY (cod_ibge)
    )""",
    """CREATE NODE TABLE IF NOT EXISTS Internacao(
        n_aih      STRING,
        ano_cmpt   INT32,
        mes_cmpt   INT32,
        dt_inter   STRING,
        dt_saida   STRING,
        dias_perm  INT32,
        morte      INT32,
        val_tot    DOUBLE,
        val_uti    DOUBLE,
        qt_diarias INT32,
        proc_solic STRING,
        proc_rea   STRING,
        marca_uti  STRING,
        PRIMARY KEY (n_aih)
    )""",
    """CREATE NODE TABLE IF NOT EXISTS Paciente(
        paciente_id STRING,
        nasc        STRING,
        sexo        STRING,
        raca_cor    STRING,
        etnia       STRING,
        nacional    STRING,
        munic_res   STRING,
        PRIMARY KEY (paciente_id)
    )""",
    """CREATE NODE TABLE IF NOT EXISTS Diagnostico(
        cid    STRING,
        PRIMARY KEY (cid)
    )""",
    """CREATE NODE TABLE IF NOT EXISTS Procedimento(
        codigo STRING,
        tipo   STRING,
        PRIMARY KEY (codigo)
    )""",
    """CREATE NODE TABLE IF NOT EXISTS AtoProfissional(
        ato_id     STRING,
        sp_naih    STRING,
        sp_procrea STRING,
        sp_atoprof STRING,
        sp_tp_ato  STRING,
        sp_qtd_ato INT32,
        sp_valato  DOUBLE,
        sp_pf_cbo  STRING,
        ano        INT32,
        mes        INT32,
        PRIMARY KEY (ato_id)
    )""",
    """CREATE NODE TABLE IF NOT EXISTS AIHRejeitada(
        n_aih_rej  STRING,
        cnes       STRING,
        dt_inter   STRING,
        dt_saida   STRING,
        diag_princ STRING,
        ano        INT32,
        mes        INT32,
        PRIMARY KEY (n_aih_rej)
    )""",
    """CREATE NODE TABLE IF NOT EXISTS Erro(
        co_erro    STRING,
        PRIMARY KEY (co_erro)
    )""",
]

_REL_DDL = [
    "CREATE REL TABLE IF NOT EXISTS REALIZOU          (FROM Hospital       TO Internacao)",
    "CREATE REL TABLE IF NOT EXISTS LOCALIZADO_EM     (FROM Hospital       TO Municipio)",
    "CREATE REL TABLE IF NOT EXISTS DE_PACIENTE       (FROM Internacao     TO Paciente)",
    "CREATE REL TABLE IF NOT EXISTS TEM_DX_PRINCIPAL  (FROM Internacao     TO Diagnostico)",
    "CREATE REL TABLE IF NOT EXISTS TEM_DX_SECUNDARIO (FROM Internacao     TO Diagnostico)",
    "CREATE REL TABLE IF NOT EXISTS SOLICITOU_PROC    (FROM Internacao     TO Procedimento)",
    "CREATE REL TABLE IF NOT EXISTS REALIZOU_PROC     (FROM Internacao     TO Procedimento)",
    "CREATE REL TABLE IF NOT EXISTS GERA_ATO          (FROM Internacao     TO AtoProfissional)",
    "CREATE REL TABLE IF NOT EXISTS SUBMETIDA_POR     (FROM AIHRejeitada   TO Hospital)",
    "CREATE REL TABLE IF NOT EXISTS TEM_ERRO          (FROM AIHRejeitada   TO Erro)",
    "CREATE REL TABLE IF NOT EXISTS RESIDE_EM         (FROM Paciente       TO Municipio)",
]


# ─── Utilitários ──────────────────────────────────────────────────────────────

def _s(col: str) -> str:
    """Cast seguro: remove espaços, converte NULL/'' para NULL."""
    return f"CAST(NULLIF(TRIM(CAST({col} AS VARCHAR)), '') AS VARCHAR)"


def _copy_to_kuzu(kcon: kuzu.Connection, table: str, df: pd.DataFrame) -> int:
    """
    Grava DataFrame no Kuzu via parquet temporário.
    Retorna número de linhas inseridas.
    """
    if df.empty:
        log.warning("  → DataFrame vazio para %-24s pulando.", table)
        return 0
    df = df.where(pd.notnull(df), None)
    with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as f:
        tmp = f.name
    try:
        df.to_parquet(tmp, index=False, engine="pyarrow")
        kcon.execute(f"COPY {table} FROM '{tmp}'")
        log.info("  ✓ %-26s %d linhas", table, len(df))
        return len(df)
    finally:
        os.unlink(tmp)


def _glob_ok(pattern: str) -> bool:
    found = glob(pattern)
    if not found:
        log.warning("Nenhum arquivo encontrado para padrão: %s", pattern)
    return bool(found)


# ─── Extração de nós ──────────────────────────────────────────────────────────

def _municipios(dc: duckdb.DuckDBPyConnection, rd: str) -> pd.DataFrame:
    return dc.execute(f"""
        SELECT DISTINCT {_s('MUNIC_MOV')} AS cod_ibge, {_s('UF_ZI')} AS uf
        FROM read_parquet('{rd}') WHERE MUNIC_MOV IS NOT NULL
        UNION
        SELECT DISTINCT {_s('MUNIC_RES')} AS cod_ibge, NULL AS uf
        FROM read_parquet('{rd}') WHERE MUNIC_RES IS NOT NULL
    """).df().drop_duplicates("cod_ibge").dropna(subset=["cod_ibge"])


def _hospitais(dc: duckdb.DuckDBPyConnection, rd: str) -> pd.DataFrame:
    return dc.execute(f"""
        SELECT DISTINCT
            {_s('CNES')}      AS cnes,
            {_s('CGC_HOSP')}  AS cgc_hosp,
            {_s('CNPJ_MANT')} AS cnpj_mant,
            {_s('COMPLEX')}   AS complex,
            {_s('FINANC')}    AS financ,
            {_s('NATUREZA')}  AS natureza,
            {_s('NAT_JUR')}   AS nat_jur
        FROM read_parquet('{rd}')
        WHERE CNES IS NOT NULL
    """).df().drop_duplicates("cnes")


def _pacientes(dc: duckdb.DuckDBPyConnection, rd: str) -> pd.DataFrame:
    """
    Pacientes deduplicados por chave composta NASC+SEXO+RACA_COR+MUNIC_RES.
    O MD5 da concatenação vira a PK — sem CPF disponível no SIH.
    """
    return dc.execute(f"""
        SELECT DISTINCT
            md5(
                COALESCE({_s('NASC')},     '') ||
                COALESCE({_s('SEXO')},     '') ||
                COALESCE({_s('RACA_COR')}, '') ||
                COALESCE({_s('MUNIC_RES')}, '')
            )               AS paciente_id,
            {_s('NASC')}    AS nasc,
            {_s('SEXO')}    AS sexo,
            {_s('RACA_COR')} AS raca_cor,
            {_s('ETNIA')}   AS etnia,
            {_s('NACIONAL')} AS nacional,
            {_s('MUNIC_RES')} AS munic_res
        FROM read_parquet('{rd}')
        WHERE NASC IS NOT NULL
    """).df().drop_duplicates("paciente_id")


def _diagnosticos(dc: duckdb.DuckDBPyConnection, rd: str) -> pd.DataFrame:
    # Agrega todos os campos CID: principal, secundário, associado, morte e DIAGSEC1-9
    secn = " UNION ".join([
        f"SELECT {_s(f'DIAGSEC{i}')} AS cid "
        f"FROM read_parquet('{rd}') WHERE DIAGSEC{i} IS NOT NULL"
        for i in range(1, 10)
    ])
    return dc.execute(f"""
        SELECT DISTINCT cid FROM (
            SELECT {_s('DIAG_PRINC')} AS cid FROM read_parquet('{rd}') WHERE DIAG_PRINC IS NOT NULL
            UNION SELECT {_s('DIAG_SECUN')} AS cid FROM read_parquet('{rd}') WHERE DIAG_SECUN IS NOT NULL
            UNION SELECT {_s('CID_ASSO')}   AS cid FROM read_parquet('{rd}') WHERE CID_ASSO   IS NOT NULL
            UNION SELECT {_s('CID_MORTE')}  AS cid FROM read_parquet('{rd}') WHERE CID_MORTE  IS NOT NULL
            UNION {secn}
        ) t WHERE cid IS NOT NULL AND cid != ''
    """).df()


def _procedimentos(dc: duckdb.DuckDBPyConnection, rd: str) -> pd.DataFrame:
    return dc.execute(f"""
        SELECT DISTINCT codigo, tipo FROM (
            SELECT {_s('PROC_SOLIC')} AS codigo, 'SOLIC' AS tipo
              FROM read_parquet('{rd}') WHERE PROC_SOLIC IS NOT NULL
            UNION
            SELECT {_s('PROC_REA')}   AS codigo, 'REA'   AS tipo
              FROM read_parquet('{rd}') WHERE PROC_REA   IS NOT NULL
        ) t WHERE codigo IS NOT NULL AND codigo != ''
    """).df().drop_duplicates("codigo")


def _internacoes(dc: duckdb.DuckDBPyConnection, rd: str) -> pd.DataFrame:
    return dc.execute(f"""
        SELECT DISTINCT
            {_s('N_AIH')}           AS n_aih,
            TRY_CAST(ANO_CMPT  AS INTEGER) AS ano_cmpt,
            TRY_CAST(MES_CMPT  AS INTEGER) AS mes_cmpt,
            {_s('DT_INTER')}        AS dt_inter,
            {_s('DT_SAIDA')}        AS dt_saida,
            TRY_CAST(DIAS_PERM AS INTEGER) AS dias_perm,
            TRY_CAST(MORTE     AS INTEGER) AS morte,
            TRY_CAST(VAL_TOT   AS DOUBLE)  AS val_tot,
            TRY_CAST(VAL_UTI   AS DOUBLE)  AS val_uti,
            TRY_CAST(QT_DIARIAS AS INTEGER) AS qt_diarias,
            {_s('PROC_SOLIC')}      AS proc_solic,
            {_s('PROC_REA')}        AS proc_rea,
            {_s('MARCA_UTI')}       AS marca_uti
        FROM read_parquet('{rd}')
        WHERE N_AIH IS NOT NULL
    """).df().drop_duplicates("n_aih")


def _atos_profissionais(dc: duckdb.DuckDBPyConnection, sp: str) -> pd.DataFrame:
    """
    PK = MD5(SP_NAIH | SP_ATOPROF | SP_TP_ATO | SP_NUM_PR | SEQUENCIA)
    Usa SEQUENCIA para diferenciar múltiplos atos do mesmo tipo na mesma AIH.
    """
    return dc.execute(f"""
        SELECT
            md5(
                COALESCE({_s('SP_NAIH')},    '') || '|' ||
                COALESCE({_s('SP_ATOPROF')}, '') || '|' ||
                COALESCE({_s('SP_TP_ATO')},  '') || '|' ||
                COALESCE({_s('SP_NUM_PR')},  '') || '|' ||
                COALESCE({_s('SEQUENCIA')},  '')
            )                                  AS ato_id,
            {_s('SP_NAIH')}                    AS sp_naih,
            {_s('SP_PROCREA')}                 AS sp_procrea,
            {_s('SP_ATOPROF')}                 AS sp_atoprof,
            {_s('SP_TP_ATO')}                  AS sp_tp_ato,
            TRY_CAST(SP_QTD_ATO AS INTEGER)    AS sp_qtd_ato,
            TRY_CAST(SP_VALATO  AS DOUBLE)     AS sp_valato,
            {_s('SP_PF_CBO')}                  AS sp_pf_cbo,
            TRY_CAST(SP_AA AS INTEGER)         AS ano,
            TRY_CAST(SP_MM AS INTEGER)         AS mes
        FROM read_parquet('{sp}')
        WHERE SP_NAIH IS NOT NULL
    """).df().drop_duplicates("ato_id")


def _aih_rejeitadas(dc: duckdb.DuckDBPyConnection, rj: str) -> pd.DataFrame:
    return dc.execute(f"""
        SELECT DISTINCT
            {_s('N_AIH')}       AS n_aih_rej,
            {_s('CNES')}        AS cnes,
            {_s('DT_INTER')}    AS dt_inter,
            {_s('DT_SAIDA')}    AS dt_saida,
            {_s('DIAG_PRINC')}  AS diag_princ,
            TRY_CAST(ANO_CMPT AS INTEGER) AS ano,
            TRY_CAST(MES_CMPT AS INTEGER) AS mes
        FROM read_parquet('{rj}')
        WHERE N_AIH IS NOT NULL
    """).df().drop_duplicates("n_aih_rej")


def _erros(dc: duckdb.DuckDBPyConnection, er: str) -> pd.DataFrame:
    return dc.execute(f"""
        SELECT DISTINCT {_s('CO_ERRO')} AS co_erro
        FROM read_parquet('{er}')
        WHERE CO_ERRO IS NOT NULL
    """).df()


# ─── Construção de arestas ────────────────────────────────────────────────────
# Para COPY FROM de arestas, Kuzu espera duas colunas com os nomes exatos
# das PRIMARY KEYs das tabelas de origem e destino (respectivamente).

def _rel(dc: duckdb.DuckDBPyConnection, query: str) -> pd.DataFrame:
    return dc.execute(query).df().dropna().drop_duplicates()


def _build_rels(dc: duckdb.DuckDBPyConnection, cfg: KGConfig) -> dict:
    """Retorna dict {nome_tabela_rel: DataFrame} para todas as arestas."""
    rd, sp, rj, er = cfg.rd_glob, cfg.sp_glob, cfg.rj_glob, cfg.er_glob

    rels = {}

    # Hospital → Internacao
    rels["REALIZOU"] = _rel(dc, f"""
        SELECT DISTINCT {_s('CNES')}  AS cnes,
                        {_s('N_AIH')} AS n_aih
        FROM read_parquet('{rd}')
        WHERE CNES IS NOT NULL AND N_AIH IS NOT NULL
    """)

    # Hospital → Municipio
    rels["LOCALIZADO_EM"] = _rel(dc, f"""
        SELECT DISTINCT {_s('CNES')}     AS cnes,
                        {_s('MUNIC_MOV')} AS cod_ibge
        FROM read_parquet('{rd}')
        WHERE CNES IS NOT NULL AND MUNIC_MOV IS NOT NULL
    """)

    # Internacao → Paciente
    rels["DE_PACIENTE"] = _rel(dc, f"""
        SELECT DISTINCT
            {_s('N_AIH')} AS n_aih,
            md5(
                COALESCE({_s('NASC')},     '') ||
                COALESCE({_s('SEXO')},     '') ||
                COALESCE({_s('RACA_COR')}, '') ||
                COALESCE({_s('MUNIC_RES')}, '')
            ) AS paciente_id
        FROM read_parquet('{rd}')
        WHERE N_AIH IS NOT NULL AND NASC IS NOT NULL
    """)

    # Internacao → Diagnostico (principal)
    rels["TEM_DX_PRINCIPAL"] = _rel(dc, f"""
        SELECT DISTINCT {_s('N_AIH')}     AS n_aih,
                        {_s('DIAG_PRINC')} AS cid
        FROM read_parquet('{rd}')
        WHERE N_AIH IS NOT NULL AND DIAG_PRINC IS NOT NULL
    """)

    # Internacao → Diagnostico (secundários DIAGSEC1-9)
    secn_union = "\nUNION\n".join([
        f"SELECT DISTINCT {_s('N_AIH')} AS n_aih, {_s(f'DIAGSEC{i}')} AS cid "
        f"FROM read_parquet('{rd}') "
        f"WHERE N_AIH IS NOT NULL AND DIAGSEC{i} IS NOT NULL AND DIAGSEC{i} != ''"
        for i in range(1, 10)
    ])
    rels["TEM_DX_SECUNDARIO"] = _rel(dc, secn_union)

    # Internacao → Procedimento (solicitado / realizado)
    rels["SOLICITOU_PROC"] = _rel(dc, f"""
        SELECT DISTINCT {_s('N_AIH')}     AS n_aih,
                        {_s('PROC_SOLIC')} AS codigo
        FROM read_parquet('{rd}')
        WHERE N_AIH IS NOT NULL AND PROC_SOLIC IS NOT NULL
    """)
    rels["REALIZOU_PROC"] = _rel(dc, f"""
        SELECT DISTINCT {_s('N_AIH')}  AS n_aih,
                        {_s('PROC_REA')} AS codigo
        FROM read_parquet('{rd}')
        WHERE N_AIH IS NOT NULL AND PROC_REA IS NOT NULL
    """)

    # Internacao → AtoProfissional
    # Reconstrói o ato_id com a mesma fórmula usada em _atos_profissionais()
    if _glob_ok(sp):
        rels["GERA_ATO"] = _rel(dc, f"""
            SELECT DISTINCT
                {_s('SP_NAIH')} AS n_aih,
                md5(
                    COALESCE({_s('SP_NAIH')},    '') || '|' ||
                    COALESCE({_s('SP_ATOPROF')}, '') || '|' ||
                    COALESCE({_s('SP_TP_ATO')},  '') || '|' ||
                    COALESCE({_s('SP_NUM_PR')},  '') || '|' ||
                    COALESCE({_s('SEQUENCIA')},  '')
                ) AS ato_id
            FROM read_parquet('{sp}')
            WHERE SP_NAIH IS NOT NULL
              AND {_s('SP_NAIH')} IN (
                  SELECT DISTINCT {_s('N_AIH')} FROM read_parquet('{rd}') WHERE N_AIH IS NOT NULL
              )
        """)

    # AIHRejeitada → Hospital
    if _glob_ok(rj):
        rels["SUBMETIDA_POR"] = _rel(dc, f"""
            SELECT DISTINCT {_s('N_AIH')} AS n_aih_rej,
                            {_s('CNES')}  AS cnes
            FROM read_parquet('{rj}')
            WHERE N_AIH IS NOT NULL AND CNES IS NOT NULL
              AND {_s('N_AIH')} IN (
                  SELECT DISTINCT {_s('N_AIH')} FROM read_parquet('{rj}') WHERE N_AIH IS NOT NULL
              )
              AND {_s('CNES')} IN (
                  SELECT DISTINCT {_s('CNES')} FROM read_parquet('{rd}') WHERE CNES IS NOT NULL
              )
        """)

    # AIHRejeitada → Erro (via tabela ER: coluna AIH = N_AIH da rejeição)
    if _glob_ok(er):
        rels["TEM_ERRO"] = _rel(dc, f"""
            SELECT DISTINCT {_s('AIH')}     AS n_aih_rej,
                            {_s('CO_ERRO')} AS co_erro
            FROM read_parquet('{er}')
            WHERE AIH IS NOT NULL AND CO_ERRO IS NOT NULL
              AND {_s('AIH')} IN (
                  SELECT DISTINCT {_s('N_AIH')} FROM read_parquet('{rj}') WHERE N_AIH IS NOT NULL
              )
        """)

    # Paciente → Municipio
    rels["RESIDE_EM"] = _rel(dc, f"""
        SELECT DISTINCT
            md5(
                COALESCE({_s('NASC')},     '') ||
                COALESCE({_s('SEXO')},     '') ||
                COALESCE({_s('RACA_COR')}, '') ||
                COALESCE({_s('MUNIC_RES')}, '')
            ) AS paciente_id,
            {_s('MUNIC_RES')} AS cod_ibge
        FROM read_parquet('{rd}')
        WHERE NASC IS NOT NULL AND MUNIC_RES IS NOT NULL
    """)

    return rels


# ─── Pipeline principal ───────────────────────────────────────────────────────

def run_etl(cfg: KGConfig = KGConfig()) -> kuzu.Database:
    """
    Executa o pipeline completo:
      parquets RD / SP / RJ / ER → Kuzu Graph DB

    Retorna kuzu.Database (já aberto) para uso imediato em queries.
    """
    # 1. Inicializa banco
    if cfg.recreate_db and Path(cfg.kuzu_db_path).exists():
        import shutil
        p = Path(cfg.kuzu_db_path)
        if p.is_dir():
            shutil.rmtree(p)
        else:
            p.unlink()
        log.info("Banco existente removido.")

    db   = kuzu.Database(cfg.kuzu_db_path)
    kcon = kuzu.Connection(db)

    # 2. Cria schema
    log.info("─── Criando schema ───")
    for ddl in _NODE_DDL + _REL_DDL:
        kcon.execute(ddl)

    # 3. DuckDB como motor de leitura/transformação
    dc = duckdb.connect()

    # 4. Carrega nós (ordem: sem dependências → com dependências)
    log.info("─── Nós ───")
    if _glob_ok(cfg.rd_glob):
        _copy_to_kuzu(kcon, "Municipio",    _municipios(dc, cfg.rd_glob))
        _copy_to_kuzu(kcon, "Hospital",     _hospitais(dc, cfg.rd_glob))
        _copy_to_kuzu(kcon, "Paciente",     _pacientes(dc, cfg.rd_glob))
        _copy_to_kuzu(kcon, "Diagnostico",  _diagnosticos(dc, cfg.rd_glob))
        _copy_to_kuzu(kcon, "Procedimento", _procedimentos(dc, cfg.rd_glob))
        _copy_to_kuzu(kcon, "Internacao",   _internacoes(dc, cfg.rd_glob))

    if _glob_ok(cfg.sp_glob):
        _copy_to_kuzu(kcon, "AtoProfissional", _atos_profissionais(dc, cfg.sp_glob))

    if _glob_ok(cfg.rj_glob):
        _copy_to_kuzu(kcon, "AIHRejeitada", _aih_rejeitadas(dc, cfg.rj_glob))

    if _glob_ok(cfg.er_glob):
        _copy_to_kuzu(kcon, "Erro", _erros(dc, cfg.er_glob))

    # 5. Carrega arestas
    log.info("─── Arestas ───")
    for rel_name, rel_df in _build_rels(dc, cfg).items():
        _copy_to_kuzu(kcon, rel_name, rel_df)

    dc.close()
    log.info("✅  ETL concluído → %s", cfg.kuzu_db_path)
    return db


# ─── Queries de validação (Colab) ─────────────────────────────────────────────

VALIDATION_QUERIES = {
    "contagem_por_tipo": """
        MATCH (h:Hospital)   RETURN 'Hospital'        AS tipo, COUNT(*) AS n UNION ALL
        MATCH (i:Internacao) RETURN 'Internacao'       AS tipo, COUNT(*) AS n UNION ALL
        MATCH (p:Paciente)   RETURN 'Paciente'         AS tipo, COUNT(*) AS n UNION ALL
        MATCH (d:Diagnostico)RETURN 'Diagnostico'      AS tipo, COUNT(*) AS n UNION ALL
        MATCH (e:Erro)       RETURN 'Erro'             AS tipo, COUNT(*) AS n
    """,
    "mortalidade_hospitalar": """
        MATCH (h:Hospital)-[:REALIZOU]->(i:Internacao)
        RETURN h.cnes AS cnes,
               COUNT(i) AS total,
               SUM(i.morte) AS obitos,
               ROUND(100.0 * SUM(i.morte) / COUNT(i), 2) AS taxa_obito_pct
        ORDER BY taxa_obito_pct DESC
        LIMIT 20
    """,
    "top_diagnosticos": """
        MATCH (i:Internacao)-[:TEM_DX_PRINCIPAL]->(d:Diagnostico)
        RETURN d.cid AS cid, COUNT(i) AS internacoes
        ORDER BY internacoes DESC
        LIMIT 20
    """,
    "rejeicoes_por_erro": """
        MATCH (a:AIHRejeitada)-[:TEM_ERRO]->(e:Erro)
        RETURN e.co_erro AS erro, COUNT(a) AS rejeicoes
        ORDER BY rejeicoes DESC
        LIMIT 20
    """,
    "distribuicao_racial": """
        MATCH (i:Internacao)-[:DE_PACIENTE]->(p:Paciente)
        RETURN p.raca_cor AS raca_cor,
               COUNT(i) AS internacoes,
               SUM(i.morte) AS obitos
        ORDER BY internacoes DESC
    """,
}


def validate(db: kuzu.Database) -> None:
    """Roda queries de validação e imprime resultados."""
    conn = kuzu.Connection(db)
    for name, q in VALIDATION_QUERIES.items():
        print(f"\n{'─'*60}")
        print(f"  {name}")
        print('─'*60)
        try:
            df = conn.execute(q).get_as_df()
            print(df.to_string(index=False))
        except Exception as exc:
            print(f"  ERRO: {exc}")


# ─── Ponto de entrada ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    cfg = KGConfig(recreate_db=True)
    db  = run_etl(cfg)
    validate(db)
