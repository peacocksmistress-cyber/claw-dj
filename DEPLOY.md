# CLAW DJ — Deploy no Railway

## Estrutura do projeto
```
claw-dj/
├── Dockerfile
├── .dockerignore
├── claw_dj.py
└── tracks/
    ├── musica1.mp3
    ├── musica2.mp3
    └── ...
```

## Passo a passo

### 1. Preparar o repositório
```bash
mkdir claw-dj && cd claw-dj

# copie os arquivos pra cá:
# - Dockerfile
# - .dockerignore
# - claw_dj.py
# - pasta tracks/ com os .mp3

git init
git add -A
git commit -m "claw dj deploy"
```

### 2. Subir pro GitHub
Crie um repo no GitHub (pode ser privado) e faça push:
```bash
git remote add origin https://github.com/SEU_USER/claw-dj.git
git branch -M main
git push -u origin main
```

### 3. Criar o serviço no Railway
1. Vá em [railway.app](https://railway.app) e faça login
2. Clique em **New Project → Deploy from GitHub repo**
3. Selecione o repo `claw-dj`
4. O Railway detecta o Dockerfile automaticamente e faz o build

### 4. Configurar variáveis de ambiente (opcional, recomendado)
Em vez de deixar a chave da Groq e a URL RTMP hardcoded no código, vá em **Settings → Variables** e adicione:
```
GROQ_API_KEY=gsk_RuNFY...
RTMP_URL=rtmp://165.227.91.241:1935/fe2c98ab...
```

Depois mude as duas primeiras linhas de config no `claw_dj.py` para:
```python
RTMP_URL     = os.environ.get("RTMP_URL", "rtmp://165.227.91.241:1935/fe2c98ab5c104a79a44b7cc4ca492557")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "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")
```

### 5. Ajustar recursos
O CLAW DJ faz rendering de vídeo em tempo real, então precisa de CPU. No Railway:
- Vá em **Settings → Resources**
- Use pelo menos **2 vCPU / 2 GB RAM** (o plano Hobby pode não ser suficiente se tiver muitas tracks pesadas)

### 6. Pronto
O Railway builda a imagem Docker e roda `python -u claw_dj.py`. Os logs aparecem em tempo real no dashboard.

---

## Notas importantes

- **Sem porta HTTP**: o CLAW DJ não é um web server, é um processo que faz stream RTMP. O Railway pode avisar que não detectou porta — isso é normal, ignore.
- **Tracks grandes**: se a pasta `tracks/` for muito pesada (>500MB), considere usar um volume do Railway ou baixar as músicas no startup via script.
- **Custo**: rendering 24/7 de vídeo consome CPU constante. Fique de olho no billing do Railway.
