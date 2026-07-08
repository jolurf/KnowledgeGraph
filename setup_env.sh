#!/usr/bin/env bash
# =============================================================================
# setup_env.sh — Cria o ambiente virtual e instala dependências
# =============================================================================
# Uso:
#   chmod +x setup_env.sh
#   ./setup_env.sh
#
# Após o setup, ative o ambiente com:
#   source .venv/bin/activate          # Linux / macOS
#   .venv\Scripts\activate             # Windows (PowerShell)
# =============================================================================

set -euo pipefail

PYTHON_MIN="3.10"
VENV_DIR=".venv"

# ── Verifica Python ────────────────────────────────────────────────────────
echo "── Verificando Python ────────────────────────────────────────────"
if command -v python3 &>/dev/null; then
    PYTHON=python3
elif command -v python &>/dev/null; then
    PYTHON=python
else
    echo "❌  Python não encontrado. Instale Python >= ${PYTHON_MIN}."
    exit 1
fi

PY_VERSION=$($PYTHON -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "   Python encontrado: $PY_VERSION  (mínimo: $PYTHON_MIN)"

# ── Cria venv ──────────────────────────────────────────────────────────────
echo ""
echo "── Criando ambiente virtual em ./${VENV_DIR} ─────────────────────"
$PYTHON -m venv "$VENV_DIR"

# ── Ativa o venv para o restante do script ────────────────────────────────
if [[ "$OSTYPE" == "msys" || "$OSTYPE" == "win32" ]]; then
    source "${VENV_DIR}/Scripts/activate"
else
    source "${VENV_DIR}/bin/activate"
fi

# ── Atualiza pip ──────────────────────────────────────────────────────────
echo ""
echo "── Atualizando pip ───────────────────────────────────────────────"
pip install --upgrade pip --quiet

# ── Instala dependências ──────────────────────────────────────────────────
echo ""
echo "── Instalando dependências ───────────────────────────────────────"
pip install \
    kuzu \
    duckdb \
    pandas \
    pyarrow \
    langchain-openai \
    langchain-core \
    langgraph \
    streamlit \
    --quiet

echo ""
echo "✅  Ambiente pronto!"
echo ""
echo "   Para ativar:"
echo "     source ${VENV_DIR}/bin/activate      # Linux / macOS"
echo "     ${VENV_DIR}\\Scripts\\activate         # Windows"
echo ""
echo "   Para rodar o ETL:"
echo "     python kg_sih_etl.py"
echo ""
echo "   Para rodar a interface:"
echo "     streamlit run app_gestor.py"
