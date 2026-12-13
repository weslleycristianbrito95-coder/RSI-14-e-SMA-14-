# Viés Macro 15M + GEX — Análise e Melhorias

## Problemas encontrados no original

### Cálculo
1. **Z-Score instável e com leitura confusa.** O numerador era vs Close[D-2] (dois dias de
   movimento medidos como um) e o σ "ao vivo" incluía o retorno parcial de hoje na amostra,
   misturando observação parcial com fechadas. Resultado: o σ mudava intradiário, o z de um
   ativo podia andar sem o preço andar (só porque o σ encolheu/cresceu), e a abertura já
   nascia deslocada pelo fechamento de ontem.
2. **RSI sem seed de Wilder.** `ewm(alpha=1/14)` desde a primeira barra não é o RSI de
   Wilder das plataformas: os primeiros valores (e, por arrasto, os atuais em séries curtas
   como 5m/15m de poucos dias) ficam deslocados.
3. **Dupla contagem no breadth.** Índices (^GSPC/^NDX/^DJI) + SPY/QQQ + setores correlacionados
   contam o mesmo movimento várias vezes; o placar vira, na prática, um placar de Nasdaq/S&P.
4. **`MAX_DATA_DELAY_MIN = 1.0` rígido demais.** Com o atraso típico do Yahoo, em vários
   momentos quase nenhum ativo passava no corte e o placar zerava/esvaziava sem o mercado
   estar fechado.

### Performance
5. **5 downloads sequenciais** (diário, 15m, 30m, 5m, 1m) a cada refresh — o tempo total era
   a soma dos cinco, dominado pela latência do Yahoo.
6. **Rolling/EWM sobre o histórico inteiro** mesmo quando só o último valor importa.
7. **GEX:** bisseção de IV com 50 iterações (precisão muito além do útil) e varredura de spot
   alocando a matriz inteira grade × contratos de uma vez (pico de memória com muitos strikes).

### Design/UX
8. Tema padrão do Streamlit com cards soltos, sidebar longa sem agrupamento, sem indicação
   visual de frescor dos dados e sem alerta quando placar e RSS discordam (justamente o
   cenário em que o usuário mais precisa de um aviso). Tabelas com altura fixa cortando linhas.

## O que foi mudado

### Cálculo
- **Z-Score clássico e estável:** σ = desvio (ddof=1) dos **20 retornos diários completos até
  D-1**, congelado durante o pregão; **z = retorno de hoje vs Close[D-1] ÷ σ**, sem subtrair
  média (mantém a leitura "quantos sigmas andou hoje").
  - *Mudança de leitura:* o z agora é comparável ao longo do dia e entre dias (mesma régua o
    pregão inteiro), abre perto de 0 e mede só o movimento de hoje. Valores não são
    comparáveis com os do app antigo — espere z menores na abertura e sem o "empurrão" do
    fechamento de ontem. RSS e card de Z usam a nova definição.
- **RSI Wilder com seed correto:** média simples dos primeiros 14 ganhos/perdas e depois
  suavização de Wilder. Valores batem com plataformas padrão após o aquecimento.
- **Breadth por grupo (opcional, padrão desligado):** toggle na sidebar; quando ligado, cada
  grupo pesa igual no placar, reduzindo a dupla contagem. Desligado = leitura idêntica à antiga.
- **`MAX_DATA_DELAY_MIN` padrão 3.0** (configurável na sidebar). Placar para de zerar por
  atraso normal do Yahoo; o badge de frescor mostra quantos ativos estão ao vivo.

### Performance
- **Downloads dos 5 intervalos em paralelo** (`ThreadPoolExecutor`): refresh tende a custar
  ~o intervalo mais lento, não a soma.
- **Caudas limitadas com aquecimento documentado:** 15m→500 barras, 30m→300, 5m→600,
  1m→900 (cobre SMA179 + sessão RTH inteira + extended). RSI/EMA mantêm aquecimento de
  sobra (>20× o período); SMA do stack calculada direto da cauda, sem rolling completo.
- **GEX:** bisseção de IV 50→**35 iterações** (erro final ~10⁻¹⁰ em IV, irrelevante);
  varredura de spot **em blocos de 32 linhas**, limitando a memória a bloco × contratos.
- **Cache alinhado ao auto-refresh:** macro TTL 25s com refresh de 30s; GEX TTL 55s com
  refresh de 60s — reruns de interação não redisparam download.

### Design/UX
- **Tema escuro consistente** via CSS: fundo com gradiente, cards com borda/sombra/raio,
  hero redesenhado, tipografia e espaçamento uniformes.
- **Sidebar em seções com expander** (Parâmetros, Alinhamento, Pesos RSS, GEX).
- **Badge de frescor** no topo: ativos ao vivo/total, atraso mediano da barra de 1m e hora
  da atualização, com cor por qualidade.
- **Alerta de divergência** placar × RSS (placar ≥55 com RSS ≤ −0,5, ou placar ≤45 com
  RSS ≥ +0,5).
- **Tabelas com altura proporcional** ao nº de linhas; gráficos com altura responsiva ao
  nº de ativos/linhas.

## O que foi preservado
Abas Viés Macro e GEX; placar 0–100 com os mesmos 8 breadths; RSS ponderado e sem
ponderação com detalhe/contribuição; alinhamento SMA 34/89/179 (1m) + EMA8 30m com alarme
sonoro/toast; BOP/RSI 5m; VWAP RTH ancorada; inversões (VIX, DXY, IEF, SHY); GEX com IV
por mid, dividend yield, zero gamma por varredura, call/put wall, fallback volume→OI,
retry/backoff e download CSV por strike. UI em pt-BR.

## Verificação feita
- `python3 -m py_compile app.py` — OK.
- Testes das funções puras com dados sintéticos (stubs de streamlit/yfinance/plotly):
  RSI (100 em alta contínua, 0 em baixa, NaN no aquecimento), Z-Score (valor exato vs σ
  conhecido), BOP, alinhamento (ALTA/BAIXA/espaçamento desigual), gamma BSM > 0 e IV
  recuperada por bisseção (0,25 → 0,25), breadth simples vs por grupo. Todos passaram.
- **Não verificado:** a UI rodando (sem Streamlit/Yahoo neste ambiente) e os downloads reais.
  Rodar `streamlit run app.py` na máquina do usuário é o teste final.
