#!/usr/bin/env python3
"""
test_llm.py — Diagnóstico de conectividade com o endpoint LLM
Uso:  python test_llm.py
"""

import sys
import json
import urllib.request
import urllib.error

HOST  = "http://plnmed.incor.usp.br:5434"
MODEL = "gemma3:27b"

SEP = "─" * 60

def ok(msg):  print(f"  ✅  {msg}")
def fail(msg): print(f"  ❌  {msg}")
def info(msg): print(f"  ℹ️   {msg}")

# ─── Teste 1: TCP básico ──────────────────────────────────────────────────────
print(f"\n{SEP}")
print("TESTE 1 — Alcança o host na porta?")
print(SEP)
import socket
try:
    host_only = HOST.replace("http://","").replace("https://","").split("/")[0]
    h, p = host_only.rsplit(":", 1)
    sock = socket.create_connection((h, int(p)), timeout=5)
    sock.close()
    ok(f"Porta TCP {p} em {h} está aberta")
except Exception as e:
    fail(f"Não conseguiu conectar: {e}")
    print("\n  Causas comuns:")
    print("  • VPN / rede corporativa necessária")
    print("  • IP bloqueado por firewall")
    print("  • Serviço não está rodando")
    sys.exit(1)

# ─── Teste 2: GET na raiz ─────────────────────────────────────────────────────
print(f"\n{SEP}")
print("TESTE 2 — Responde HTTP na raiz?")
print(SEP)
for path in ["/", "/v1", "/api"]:
    url = HOST + path
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            body = r.read(300).decode(errors="replace")
            ok(f"GET {path}  →  HTTP {r.status}")
            info(f"Resposta: {body[:200]}")
    except urllib.error.HTTPError as e:
        info(f"GET {path}  →  HTTP {e.code} ({e.reason})")
    except Exception as e:
        fail(f"GET {path}  →  {e}")

# ─── Teste 3: endpoint /v1/models (OpenAI-compat) ────────────────────────────
print(f"\n{SEP}")
print("TESTE 3 — Lista modelos disponíveis  (/v1/models)?")
print(SEP)
try:
    url = HOST + "/v1/models"
    req = urllib.request.Request(url, headers={
        "Authorization": "Bearer x",
        "Content-Type": "application/json",
    })
    with urllib.request.urlopen(req, timeout=10) as r:
        data = json.loads(r.read())
        ok(f"HTTP {r.status} — modelos encontrados:")
        for m in data.get("data", []):
            info(f"  • {m.get('id','?')}")
except urllib.error.HTTPError as e:
    body = e.read(500).decode(errors="replace")
    fail(f"HTTP {e.code}: {body[:300]}")
except Exception as e:
    fail(str(e))

# ─── Teste 4: /api/tags (Ollama nativo) ──────────────────────────────────────
print(f"\n{SEP}")
print("TESTE 4 — Ollama nativo  (/api/tags)?")
print(SEP)
try:
    url = HOST + "/api/tags"
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=10) as r:
        data = json.loads(r.read())
        ok("Servidor Ollama detectado — modelos disponíveis:")
        for m in data.get("models", []):
            info(f"  • {m.get('name','?')}")
except urllib.error.HTTPError as e:
    info(f"Não é Ollama nativo (HTTP {e.code})")
except Exception as e:
    info(f"Não respondeu como Ollama: {e}")

# ─── Teste 5: chamada de completion ──────────────────────────────────────────
print(f"\n{SEP}")
print(f"TESTE 5 — Completion real  (modelo: {MODEL})?")
print(SEP)
payload = json.dumps({
    "model": MODEL,
    "messages": [{"role": "user", "content": "Responda apenas: OK"}],
    "max_tokens": 10,
    "temperature": 0,
}).encode()

try:
    url = HOST + "/v1/chat/completions"
    req = urllib.request.Request(url, data=payload, method="POST", headers={
        "Authorization": "Bearer x",
        "Content-Type": "application/json",
    })
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read())
        content = data["choices"][0]["message"]["content"]
        ok(f"Completion OK — resposta: '{content}'")
except urllib.error.HTTPError as e:
    body = e.read(500).decode(errors="replace")
    fail(f"HTTP {e.code}")
    info(f"Body: {body[:400]}")
    # Tenta path alternativo /api/chat (Ollama)
    print("\n  Tentando /api/chat (Ollama nativo)…")
    payload2 = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": "Responda apenas: OK"}],
        "stream": False,
    }).encode()
    try:
        url2 = HOST + "/api/chat"
        req2 = urllib.request.Request(url2, data=payload2, method="POST",
                                       headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req2, timeout=30) as r2:
            data2 = json.loads(r2.read())
            content2 = data2.get("message", {}).get("content", "?")
            ok(f"/api/chat funcionou — resposta: '{content2}'")
            info("→ No config.py, ajuste LLM_HOST para terminar em /v1 se necessário,")
            info("  ou use base_url com o path completo.")
    except Exception as e2:
        fail(f"/api/chat também falhou: {e2}")
except Exception as e:
    fail(str(e))

print(f"\n{SEP}")
print("Diagnóstico concluído.")
print(SEP)