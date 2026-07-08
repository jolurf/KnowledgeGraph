# =============================================================================
# config.py — Configuração central do projeto KG-SIH
# =============================================================================
# Edite aqui os caminhos e parâmetros. Ambos os scripts (ETL e app)
# importam deste arquivo.
# =============================================================================

from pathlib import Path

# ─── Caminhos dos dados ───────────────────────────────────────────────────────

# Diretório raiz onde estão os parquets do DATASUS
DATA_DIR = Path("/home/joao/Área de Trabalho/datasos/Projeto_hospital/")

# Globs para cada tabela (ajuste se os arquivos tiverem outros prefixos)
RD_GLOB = str(DATA_DIR / "rd_total.parquet")
SP_GLOB = str(DATA_DIR / "sp_total.parquet")
RJ_GLOB = str(DATA_DIR / "erros_naih_rj.parquet")
ER_GLOB = str(DATA_DIR / "erros_er.parquet")

# ─── Banco Kuzu ───────────────────────────────────────────────────────────────

KUZU_DB_PATH = "kg_sih_db"   # pasta criada localmente

# ─── Modelo de linguagem ──────────────────────────────────────────────────────

# Endpoint OpenAI-compatível do INCOR (já inclui o /v1)
LLM_HOST  = "http://plnmed.incor.usp.br:5434/v1"
LLM_MODEL = "gpt-oss:120b"   # ver modelos: http://plnmed.incor.usp.br:5434/api/tags
