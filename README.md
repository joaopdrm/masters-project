# Identificação sem rótulos da natureza de desvios de conceito em inspeção visual industrial

> **Dissertação de mestrado**: Programa de Pós-Graduação *Stricto Sensu* em Modelagem Computacional e Tecnologia Industrial, SENAI CIMATEC.
> Autor: João Pedro Rezende Marcelino. Orientador: Prof. Dr. Aloísio Santos Nascimento Filho.

O projeto reutiliza o aparato estatístico do PaDiM (Gaussianas multivariadas e distância de Mahalanobis sobre características de uma CNN congelada) em dois níveis: por posição espacial, para detectar anomalias, e por camada intermediária, para caracterizar desvios de conceito sem rótulos. No escopo atual da dissertação (versão 3), a distância de cada camada é dividida pelo percentil 99 das distâncias da referência normal, e a camada com a maior razão indica a natureza da perturbação: `layer1` aponta perturbação fotométrica; `layer2` e `layer3`, geométrica. A regra de alarme por janela e o adaptador leve continuam no código como base para os trabalhos futuros.

- A dissertação e os demais documentos do mestrado ficam em `descricao/`, pasta mantida só na cópia local. Do repositório fazem parte apenas os dois scripts que geram as tabelas e as figuras da versão 3 a partir dos CSVs de `results/`.
- Tudo roda em CPU; a GPU é opcional (`--cuda`).

## Estrutura do repositório

```
masters-project/
├── padim_drift/               núcleo do método (pacote Python)
│   ├── feature_extractor.py       ResNet18/MobileNetV2 congelada com forward hooks
│   ├── padim_model.py             PaDiM: Gaussianas por posição espacial
│   ├── drift_detector.py          uma Gaussiana por camada, distância de Mahalanobis
│   ├── trainer_finetune.py        adaptador leve com EWC
│   └── inference_pipeline.py      integra os componentes acima
├── main.py                    CLI: train / infer / run
├── experimentos/              scripts que geram os resultados
├── descricao/v3/              scripts das tabelas e figuras da dissertação (o resto da pasta fica só na cópia local)
├── requirements.txt           dependências
├── requirements-lock.txt      versões exatas do ambiente dos experimentos
└── pyproject.toml             instalação do pacote padim_drift
```

Ficam fora do controle de versão: `data/` (conjuntos de dados), `checkpoints/` (modelos treinados), `results/` (CSVs e logs gerados), `descricao/` (textos da dissertação; só os dois scripts de `descricao/v3/` são versionados), `env/` e `third_party/`.

### Scripts de `experimentos/`

| Script | Função |
|---|---|
| `eval_comparacao_homogenea.py` | Protocolo das versões 2 e 3: referência em 70% do train/good, avaliação na reserva, distâncias por camada para cada imagem |
| `agrega_comparacao_homogenea.py` | Agrega as 27 categorias em `results/comparacao_homogenea_*.csv` |
| `eval_semantic_drift.py` | Teste semântico: imagens normais de outras categorias |
| `mede_custo.py` | Tempo por imagem de cada etapa e memória dos dois ramos, em CPU |
| `prepare_visa.py` | Converte o VisA para a estrutura de pastas do MVTec AD |
| `simulate_drift.py` | Perturbações sintéticas (`DriftStream`, `apply_drift`) e simulação por categoria |
| `test_drift.py` | Usa os defeitos do MVTec AD como mudança de distribuição |
| `analise_camadas.py`, `eval_type_identification.py` | Dominância por camada no protocolo inicial |
| `eval_adaptation_recovery.py` | Efeito do adaptador sobre o desvio, as imagens normais e os defeitos |
| `baseline_traditional.py`, `baseline_neural.py`, `baseline_driftlens.py` | Detectores de comparação do protocolo inicial |
| `run_extra_categories.py`, `run_visa_categories.py`, `run_all_categories.py` | Execução em lote do protocolo inicial |
| `eval_auroc.py` | AUROC e AP por imagem a partir do CSV de `main.py infer` |
| `gerar_post_linkedin.py` | Figuras e texto de divulgação |

Os scripts do protocolo inicial têm falhas documentadas na nota de revisão da versão 2 da dissertação (imagens de treino no fluxo, janelas diferentes entre categorias). Para resultados novos, use `eval_comparacao_homogenea.py`.

## Início rápido

### Instalação

```bash
python -m venv env
env\Scripts\activate                       # Windows (Linux/macOS: source env/bin/activate)
pip install -r requirements.txt
pip install -e .                           # instala o pacote padim_drift em modo editável
python -m padim_drift.feature_extractor    # teste: imprime torch.Size([1, 448, 56, 56])
```

O DriftLens oficial, usado só na comparação entre detectores, não é instalável pelo pip. Clone o repositório dos autores:

```bash
git clone https://github.com/grecosalvatore/drift-lens third_party/drift-lens
cd third_party/drift-lens && git checkout 0b7b943
```

### Dados

- **MVTec AD** em `data/mvtec_anomaly_detection/<categoria>/{train/good,test/<tipo>}` ([download](https://www.mvtec.com/company/research/datasets/mvtec-ad)).
- **VisA**: extraia `VisA_20220922.tar` em `data/VisA_20220922` e rode `python experimentos/prepare_visa.py`, que gera `data/visa_mvtec`.

### Reproduzir os resultados da dissertação (versão 3)

Todos os comandos partem da raiz do repositório.

```bash
# uma execução por categoria do MVTec AD (15 no total, cerca de 2 min cada em CPU)
python experimentos/eval_comparacao_homogenea.py --category bottle

# uma execução por categoria do VisA (12 no total)
python experimentos/eval_comparacao_homogenea.py --category candle --data_root data/visa_mvtec \
    --out_dir results/visa/candle --save_dir checkpoints/visa/homogeneo/candle --no_classic

python experimentos/agrega_comparacao_homogenea.py

python experimentos/eval_semantic_drift.py --ckpt_root checkpoints/homogeneo \
    --bases bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper \
    --out_csv results/semantic_drift_homogeneo.csv

# custo computacional por imagem, em CPU (usa os modelos salvos em checkpoints/homogeneo/bottle)
python experimentos/mede_custo.py --category bottle
```

### Montar a dissertação (versão 3)

As tabelas e as figuras saem dos CSVs de `results/` pelos dois scripts versionados (`descricao/v3/gera_tabelas_v3.py` e `descricao/v3/build_figuras_v3.py`). A montagem completa do documento requer o restante da pasta `descricao/`, que não está no repositório, o [pandoc](https://pandoc.org) e, para exportar o PDF, o Microsoft Word.

```bash
python descricao/v3/build_ref_v3.py
python descricao/v3/build_figuras_v3.py
python descricao/v3/gera_tabelas_v3.py
python descricao/v3/build_dissertacao_v3.py
cd descricao && pandoc v3/dissertacao_mcti_v3.md -o v3/dissertacao_mcti_v3.docx --reference-doc=v3/ref_abnt_v3.docx --resource-path=. && cd ..
python descricao/v3/pos_processa_v3.py
powershell -ExecutionPolicy Bypass -File descricao/v3/exporta_pdf_v3.ps1
```

---

# Documentação técnica

As seções abaixo descrevem o código do pacote `padim_drift`, incluindo a regra de alarme e o adaptador, que ficaram fora do escopo da versão 3 da dissertação.

## Índice

1. [Motivação e contexto industrial](#1-motivação-e-contexto-industrial)
2. [O problema do concept drift](#2-o-problema-do-concept-drift)
3. [Por que PaDiM?](#3-por-que-padim)
4. [Visão geral da arquitetura](#4-visão-geral-da-arquitetura)
5. [Módulos em detalhe](#5-módulos-em-detalhe)
   - 5.1 [feature_extractor.py](#51-feature_extractorpy)
   - 5.2 [padim_model.py](#52-padim_modelpy)
   - 5.3 [drift_detector.py](#53-drift_detectorpy)
   - 5.4 [trainer_finetune.py](#54-trainer_finetunepy)
   - 5.5 [inference_pipeline.py](#55-inference_pipelinepy)
6. [Instalação](#6-instalação)
7. [Dataset MVTec AD](#7-dataset-mvtec-ad)
8. [Fluxo completo passo a passo](#8-fluxo-completo-passo-a-passo)
9. [Comandos de linha de comando](#9-comandos-de-linha-de-comando)
10. [Simulação de drift industrial](#10-simulação-de-drift-industrial)
11. [Resultados experimentais](#11-resultados-experimentais)
12. [Parâmetros e configurações](#12-parâmetros-e-configurações)
13. [Otimização para edge devices](#13-otimização-para-edge-devices)
14. [Referências](#14-referências)

---

## 1. Motivação e contexto industrial

Imagine uma linha de produção de garrafas numa fábrica. Uma câmara industrial captura imagens de cada garrafa que passa pela esteira. Um modelo de visão computacional foi treinado durante uma semana com centenas de imagens de garrafas perfeitas e está a funcionar bem — detecta rachaduras, contaminação e deformações com alta precisão.

Duas semanas depois do modelo entrar em produção, a fábrica substitui as lâmpadas fluorescentes antigas por LEDs de alta eficiência. As garrafas são as mesmas, o processo é o mesmo, mas as imagens agora parecem ligeiramente diferentes — o reflexo mudou, o contraste aumentou. O modelo começa a classificar garrafas perfeitas como defeituosas e vice-versa. A taxa de falsos alarmes sobe de 0.5% para 12%. A linha de produção perde eficiência.

O pior: **ninguém percebe imediatamente**, porque não há rótulos em tempo real. Não há um humano a verificar cada predição para calcular a taxa de erro do modelo.

Este fenômeno — a distribuição dos dados reais mudar após o treino, invalidando o modelo — chama-se **concept drift**.

Os sistemas de IA na indústria enfrentam este problema constantemente:

- **Desgaste de equipamento**: lentes de câmara acumulam poeira, sensores degradam
- **Variação de iluminação**: mudança de luzes, variação sazonal da luz natural
- **Variação de processo**: fornecedores diferentes, matérias-primas com aparência ligeiramente diferente
- **Manutenção**: após substituição de peças, as condições visuais mudam

Este sistema resolve o problema de forma **autónoma, sem rótulos, e diretamente no dispositivo de borda** — sem enviar dados para a nuvem.

---

## 2. O problema do concept drift

### Por que os métodos clássicos não funcionam aqui

A literatura tradicional de detecção de drift usa métodos como EDDM, HDDM e ADWIN, que monitoram a **taxa de erro do modelo ao longo do tempo**. O problema é óbvio: precisam de rótulos contínuos para calcular o erro. Numa fábrica real, rotular cada imagem em tempo real é operacionalmente inviável.

Métodos mais recentes usam **entropia** ou **energia** das predições finais do modelo. Mas Li et al. (2024) demonstraram que modelos tendem a se tornar **sobreconfiantes** à medida que o drift se intensifica — o modelo classifica variações como dados conhecidos com alta confiança, precisamente quando deveria estar a sinalizar incerteza. A entropia das predições finais falha em detectar drift gradual.

### A solução: mapas de características intermediárias

Em vez de olhar para a saída final do modelo, este sistema monitora as **representações internas da rede neural** — os mapas de características (feature maps) extraídos das camadas intermediárias da CNN.

A intuição é simples: se a iluminação mudar, os gradientes de baixo nível na primeira camada da rede vão mudar. Isso acontece **antes** que a predição final seja comprometida. As camadas intermediárias detectam a mudança mais cedo do que a saída do modelo.

Este é o mesmo mecanismo que o PaDiM usa para detecção de anomalia — e esta dissertação propõe **reutilizá-lo para detecção de drift**, unificando os dois problemas sob a mesma representação estatística (distância de Mahalanobis).

---

## 3. Por que PaDiM?

O **PaDiM** (Patch Distribution Modeling, Defard et al., ICPR 2021 — [arxiv.org/abs/2011.08785](https://arxiv.org/abs/2011.08785)) foi escolhido como método base por quatro razões:

### 3.1 Treina apenas com dados normais

Não precisa de imagens defeituosas para treinar. Na indústria, defeitos são raros e difíceis de coletar em quantidade suficiente. O modelo aprende exclusivamente com imagens normais (garrafa perfeita, cabo intacto, etc.) e qualquer desvio em relação a essa distribuição é tratado como anomalia.

### 3.2 Fundamentação estatística sólida

Para cada posição espacial (i, j) do mapa de features, o PaDiM ajusta uma distribuição Gaussiana multivariada:

$$\mathcal{N}(\mu_{ij},\ \Sigma_{ij})$$

onde $\mu_{ij}$ é o vetor médio e $\Sigma_{ij}$ é a matriz de covariância calculados a partir de todas as imagens de treino naquela posição. O score de anomalia é a **distância de Mahalanobis**:

$$d(x_{ij}) = \sqrt{(x_{ij} - \mu_{ij})^T \cdot \Sigma_{ij}^{-1} \cdot (x_{ij} - \mu_{ij})}$$

Quanto maior a distância, mais diferente o patch é da distribuição normal → mais anômalo.

### 3.3 O mesmo mecanismo serve para drift

A grande vantagem para esta dissertação: se aplicarmos Mahalanobis não por patch mas **por imagem inteira** (com Global Average Pooling), obtemos um score de drift. Um único mecanismo estatístico resolve dois problemas: detecção de anomalia local (por pixel) e detecção de drift global (por imagem).

### 3.4 Eficiência para edge devices

O PaDiM com ResNet18 é ordens de magnitude mais leve que métodos baseados em transformer ou WideResNet50. A projeção aleatória reduz os 448 canais para 100 antes de calcular covariâncias, tornando o modelo viável em CPU e hardware embarcado (Jetson Nano, Raspberry Pi 4+).

---

## 4. Visão geral da arquitetura

```
╔══════════════════════════════════════════════════════════════╗
║                    FASE DE TREINO                            ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  Imagens normais (good/)                                     ║
║         │                                                    ║
║         ▼                                                    ║
║  FeatureExtractor (ResNet18 — backbone CONGELADO)            ║
║         │                                                    ║
║         ├──► features concatenados (1,448,56,56)             ║
║         │         └──► PaDiMModel.fit()                      ║
║         │              3136 Gaussianas por pixel             ║
║         │                                                    ║
║         └──► features por camada {layer1, layer2, layer3}    ║
║                   └──► DriftDetector.build_reference()       ║
║                        3 Gaussianas por imagem               ║
╚══════════════════════════════════════════════════════════════╝

╔══════════════════════════════════════════════════════════════╗
║                    FASE DE INFERÊNCIA                        ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  Imagem nova (stream batch=1)                                ║
║         │                                                    ║
║         ▼                                                    ║
║  FeatureExtractor  ──────────────────────────────────────┐   ║
║         │                                                │   ║
║         ▼ concat (1,448,56,56)    ▼ dict por camada      │   ║
║  PaDiMModel.score()         DriftDetector.update()       │   ║
║         │                         │                      │   ║
║         ▼                         ▼                      │   ║
║  mapa (56×56)           DriftResult:                     │   ║
║  anomaly_score            layer1: 2.90  ← ALTO           │   ║
║                           layer2: 1.73                   │   ║
║                           layer3: 1.98                   │   ║
║                           combined: 2.20                 │   ║
║                           is_drift: True                 │   ║
║                                  │                       │   ║
║                           drift acumulado?               │   ║
║                                  │ sim (N eventos)       │   ║
║                                  ▼                       │   ║
║                        PartialFineTuner.adapt()          │   ║
║                          Adapter (30 steps)              │   ║
║                          EWC penalty                     │   ║
║                          PaDiM re-fit                    │   ║
╚══════════════════════════════════════════════════════════════╝
```

---

## 5. Módulos em detalhe

Os cinco módulos ficam no pacote `padim_drift/`; importe-os como `from padim_drift.drift_detector import DriftDetector`.

### 5.1 `feature_extractor.py`

Este módulo é responsável por extrair as representações internas da rede neural. A ResNet18 pré-treinada no ImageNet é carregada, mas **nunca é re-treinada** — serve apenas como extractor de características visuais genéricas.

#### Como funcionam os hooks

A técnica de *forward hooks* do PyTorch permite capturar a saída de qualquer camada da rede sem modificar o código da rede em si:

```python
def _make_hook(self, name: str):
    def hook(module, input, output):
        self._feature_maps[name] = output.detach()
    return hook

# Registar hook na layer2 da ResNet18
module = getattr(self.backbone, "layer2")
module.register_forward_hook(self._make_hook("layer2"))
```

Quando `backbone(x)` é chamado, o hook armazena automaticamente a saída de `layer2` durante o forward pass — sem nenhum custo computacional extra.

#### Por que três camadas?

```
ResNet18:
  input (3, 224, 224)
       │
  conv1 + maxpool
       │
  layer1 ──► (64, 56, 56)   ← Bordas, gradientes, texturas básicas
       │
  layer2 ──► (128, 28, 28)  ← Formas, texturas compostas
       │
  layer3 ──► (256, 14, 14)  ← Partes de objetos, estruturas complexas
       │
  layer4 ──► (512, 7, 7)    ← Não usado (muito abstracto)
       │
  avgpool + fc ──► classificação (não usada)
```

Os mapas de layer1, layer2 e layer3 são todos redimensionados para (56, 56) com interpolação bilinear e concatenados → tensor final (1, 448, 56, 56).

#### API do módulo

```python
extractor = FeatureExtractor(backbone_name="resnet18", output_size=(56, 56))

# Retorna tensor concatenado (1, 448, 56, 56) — para PaDiM
concat = extractor.extract(x)

# Retorna dict com tensor por camada — para DriftDetector
per_layer = extractor.extract_per_layer(x)
# {
#   "layer1": tensor(1, 64, 56, 56),
#   "layer2": tensor(1, 128, 56, 56),
#   "layer3": tensor(1, 256, 56, 56)
# }

# Info sobre cada camada
extractor.get_layer_channels()   # {"layer1": 64, "layer2": 128, "layer3": 256}
extractor.total_channels         # 448
```

Um único forward pass gera as duas saídas (concat e por camada) graças a `extract_per_layer()` que internamente guarda os tensores individuais antes de concatenar.

---

### 5.2 `padim_model.py`

Implementa o PaDiM original (Defard et al., 2021). Modela a distribuição normal dos patches de imagem como um conjunto de Gaussianas multivariadas.

#### Projeção aleatória (otimização de memória)

448 canais geram uma matriz de covariância 448×448 — inviável para 3136 posições espaciais. A solução do paper é uma **projeção aleatória** antes de calcular covariâncias:

```python
# Semente fixa → reprodutível
torch.manual_seed(42)
proj_matrix = torch.randn(448, 100)  # 448 → 100 dimensões
proj_matrix /= sqrt(100)

# Aplicar a cada vetor de feature
feat_projected = feat @ proj_matrix  # (N, 3136, 448) → (N, 3136, 100)
```

Isso reduz a covariância de 448×448 para 100×100 — 20× menos memória — sem perda significativa de precisão (garantido pela teoria de Johnson-Lindenstrauss).

#### Processo de treino (fit)

```python
padim = PaDiMModel(n_channels=448, spatial_size=(56,56), reduce_dim=100)

# Coletar features de todas as imagens de treino
features = [extractor.extract(img) for img in train_images]
# features = lista de tensores (1, 448, 56, 56)

padim.fit(features)
# Para cada uma das 3136 posições (i,j):
#   1. Coletam-se os vetores de features de todas as N imagens nessa posição
#   2. Calcula-se μᵢⱼ = média dos N vetores
#   3. Calcula-se Σᵢⱼ = covariância + ε·I (regularização)
#   4. Armazena-se Σᵢⱼ⁻¹ = inversa da covariância (para score rápido)
```

A inversão é feita por chunks de 512 posições para não saturar a memória RAM.

#### Processo de inferência (score)

```python
score_map = padim.score(feat)  # (1, 1, 56, 56)

# Para cada posição (i,j):
#   d = sqrt( (f - μᵢⱼ)ᵀ · Σᵢⱼ⁻¹ · (f - μᵢⱼ) )
# Resultado: mapa 56×56 onde cada valor é o grau de anomalia nesse patch
```

O score final da imagem é o **máximo** do mapa — a posição mais anômala domina.

---

### 5.3 `drift_detector.py`

Este é o módulo de **contribuição central da dissertação**. Implementa detecção de concept drift label-free usando os mesmos mapas de características intermediárias do PaDiM, mas operando ao nível de imagem (não de patch).

#### A ideia central: uma Gaussiana por camada

Para cada camada monitorada, mantém-se uma distribuição Gaussiana de referência ajustada durante o treino. A diferença para o PaDiM é que aqui o vetor de features é obtido por **Global Average Pooling** (uma única média sobre toda a resolução espacial), não por patch individual:

```
feature_map (1, C, H, W)
    └──► GAP ──► vetor (1, C)          [C = 64/128/256 por camada]
           └──► projeção aleatória ──► vetor (1, 32)
                    └──► Mahalanobis vs. Gaussiana de treino da camada
```

Isso produz um único número por camada por imagem — o custo de memória é constante independentemente do tamanho da imagem.

#### Por que monitorar por camada separadamente?

```
┌─────────────┬──────────────────┬────────────────────────────────────┐
│ Camada      │ Semântica CNN    │ Tipo de drift que detecta PRIMEIRO │
├─────────────┼──────────────────┼────────────────────────────────────┤
│ layer1 (L1) │ textura, bordas  │ iluminação, ruído, sensor, blur    │
│ layer2 (L2) │ estrutura local  │ variação geométrica, posicionamento│
│ layer3 (L3) │ padrão global    │ mudança de produto, categoria      │
└─────────────┴──────────────────┴────────────────────────────────────┘
```

Monitorar cada camada separadamente permite não só **detectar** o drift mas também **classificar o tipo** de drift — informação útil para o operador de manutenção.

Exemplo real da saída do sistema para uma imagem com drift de iluminação:

```python
DriftResult(
    layer_distances = {
        "layer1": 2.90,  # ← layer1 dispara primeiro — confirma drift de textura/luz
        "layer2": 1.73,
        "layer3": 1.98,
    },
    combined_score = 2.20,
    threshold      = 0.50,
    is_drift       = True,
    drift_layers   = ["layer1 (textura/iluminacao)", ...]
)
```

#### Janela deslizante — evitar falsos positivos

Uma única imagem com score elevado pode ser uma anomalia local, não drift. O sistema usa uma janela deslizante:

```python
# Janela dos últimos 30 scores
window = deque(maxlen=30)
window.append(combined_score)

# Drift só é declarado quando a MÉDIA da janela excede o limiar
is_drift = (len(window) == 30) and (mean(window) > threshold)
```

Isso garante que o drift é um fenômeno **persistente** na distribuição dos dados, não um evento isolado.

#### Calibração automática do limiar

Durante o treino, o sistema calcula as distâncias de Mahalanobis de todas as imagens normais e define o limiar como o **99º percentil** dessas distâncias:

```python
# Durante build_reference():
train_distances = [mahal(feat) for feat in train_features]
threshold = np.percentile(train_distances, 99.0)
# → Menos de 1% das imagens normais são classificadas como drift
```

Não é necessário definir o limiar manualmente.

#### Buffer de outliers

Amostras com distância acima do limiar são armazenadas num buffer priorizado:

```python
# Armazena até 200 outliers por camada
# Quando cheio, substitui a amostra de menor distância
self.outlier_buffer: Dict[str, List[Tuple[float, Tensor]]] = {
    "layer1": [],
    "layer2": [],
    "layer3": [],
}
```

Estes outliers são depois usados como pseudo-dados para adaptar o modelo — sem necessidade de rótulos.

---

### 5.4 `trainer_finetune.py`

Responsável pela adaptação do modelo após detecção de drift. Resolve dois problemas simultâneos: **adaptar ao novo domínio** e **não esquecer o domínio original**.

#### ChannelAdapter — o mínimo de parâmetros possível

```python
class ChannelAdapter(nn.Module):
    def __init__(self, dim=32, bottleneck_ratio=4):
        hidden = max(dim // bottleneck_ratio, 16)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),   # 32 → 8
            nn.ReLU(),
            nn.Linear(hidden, dim),   # 8 → 32
        )
        # Inicializado a zero → começa como identidade
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return x + self.net(x)  # residual — sempre próximo da identidade
```

Com `dim=32`, o adapter tem apenas ~300 parâmetros treináveis — irrelevante em termos de memória e compute.

#### Estratégia de treino

O processo de adaptação usa os outliers acumulados como pseudo-dados:

```python
# Objetivo: mapear features dos outliers em direção à distribuição de referência
for vec in outlier_vectors:
    adapted = adapter(vec)
    loss = MSE(adapted, ref_mean)   # puxar para o centro da distribuição normal
```

A intuição: se o drift deslocou a distribuição, o adapter aprende a "desfazer" esse deslocamento, mapeando os novos dados de volta para o espaço onde o PaDiM foi treinado.

#### EWC — Elastic Weight Consolidation (anti-catastrophic forgetting)

Sem regularização, o adapter poderia "esquecer" como lidar com os dados originais ao adaptar-se aos novos. O EWC adiciona uma penalidade que mantém os pesos próximos dos valores anteriores, ponderados pela importância de Fisher:

```
loss_total = loss_adaptação + λ · Σᵢ Fᵢ · (θᵢ - θᵢ*)²
```

onde:
- $F_i$ = importância de Fisher do parâmetro $i$ (quão crítico é para o comportamento anterior)
- $\theta_i^*$ = valor anterior do parâmetro
- $\lambda$ = peso do trade-off (padrão: 500)

Parâmetros com alta importância de Fisher são penalizados fortemente se mudarem → o modelo preserva o comportamento que era importante antes da adaptação.

---

### 5.5 `inference_pipeline.py`

Orquestra todos os módulos num stream contínuo de imagens, image a image, seguro para batch=1.

#### Eficiência: um único forward pass

Para cada imagem, em vez de chamar `extract()` (para PaDiM) e depois `extract_per_layer()` (para DriftDetector) separadamente — o que faria dois forward passes — o pipeline usa `_extract_both()`:

```python
def _extract_both(self, image_path):
    img = Image.open(image_path).convert("RGB")
    x = self.transform(img).unsqueeze(0)

    # extract_per_layer faz UM ÚNICO forward pass e devolve o dict por camada
    per_layer = self.extractor.extract_per_layer(x)

    # concat é simplesmente torch.cat — sem forward pass extra
    concat = torch.cat(list(per_layer.values()), dim=1)

    return concat, per_layer
```

Um forward pass → dois outputs → PaDiM e DriftDetector processados.

#### Lógica de adaptação automática

```python
if drift_result.is_drift:
    self._drift_count += 1

    if self._drift_count % self.adapt_every == 0:
        # Executar adaptação parcial
        outliers = self.detector.get_top_outliers_combined(n=20)
        ref_mean = self.detector.gaussians["layer3"].mean
        self.finetuner.adapt(outliers, ref_mean)
        self.padim.fit(self._train_features)   # re-fit PaDiM
        self.detector.reset_window()           # nova janela após adaptação
```

A adaptação é executada a cada `adapt_every` eventos de drift (padrão: 10) — não a cada imagem, para não sobrecarregar o CPU.

---

## 6. Instalação

Veja [Início rápido](#início-rápido). Em resumo: `pip install -r requirements.txt` seguido de `pip install -e .` na raiz do repositório. Para conferir, `python -m padim_drift.feature_extractor` deve imprimir `[FeatureExtractor] Output shape: torch.Size([1, 448, 56, 56])`.

---

## 7. Dataset MVTec AD

O sistema foi desenvolvido e testado com o **MVTec Anomaly Detection Dataset** (Bergmann et al., 2019).

Download: https://www.mvtec.com/company/research/datasets/mvtec-ad

Estrutura de diretórios esperada após download e extração:

```
data/
└── mvtec_anomaly_detection/
    ├── bottle/
    │   ├── train/
    │   │   └── good/                ← 209 imagens normais (usado no treino)
    │   │       ├── 000.png
    │   │       ├── 001.png
    │   │       └── ...
    │   └── test/
    │       ├── good/                ← imagens normais de teste
    │       ├── broken_large/        ← defeito: rachaduras grandes
    │       ├── broken_small/        ← defeito: rachaduras pequenas
    │       └── contamination/       ← defeito: contaminação
    ├── cable/
    │   ├── train/good/
    │   └── test/
    │       ├── good/
    │       ├── bent_wire/
    │       ├── cut_inner_insulation/
    │       └── ...
    ├── capsule/
    ├── carpet/
    └── grid/
```

> **Importante:** o sistema usa **exclusivamente** as imagens de `train/good/` para treinar o modelo. As imagens de `test/` são usadas apenas para avaliação — nunca entram no treino.

---

## 8. Fluxo completo passo a passo

### Fase 1: Treino

```
209 imagens normais de bottle/train/good/
              │
              │  Para cada imagem:
              ▼
    ResNet18 forward pass (sem gradientes)
              │
      ┌───────┴───────────┐
      │                   │
      ▼                   ▼
   concat              per_layer
(1,448,56,56)    {layer1, layer2, layer3}
      │                   │
      ▼                   ▼
 PaDiMModel.fit()   DriftDetector.build_reference()
                          │
 3136 Gaussianas    3 Gaussianas (uma por camada)
 por pixel          por imagem inteira (GAP)
      │                   │
      ▼                   ▼
 checkpoints/       limiar calibrado no
 bottle/padim.pt    99º percentil das
                    distâncias de treino
```

### Fase 2: Inferência (stream contínuo)

```
Nova imagem chega
      │
      ▼
ResNet18 forward (único)
      │
      ├── concat (1,448,56,56) ──► PaDiMModel.score()
      │                                   │
      │                              mapa 56×56
      │                              anomaly_score = max(mapa)
      │
      └── per_layer {l1,l2,l3} ──► DriftDetector.update()
                                          │
                                    Mahalanobis por camada
                                    Score combinado
                                    Janela deslizante
                                          │
                                   is_drift?
                                   /         \
                                 não          sim → acumular outlier
                                  │                    │
                                  │              N eventos?
                                  │             /         \
                                  │           não          sim
                                  │            │            │
                                  │            │    PartialFineTuner.adapt()
                                  │            │    20 steps, EWC
                                  │            │    PaDiM re-fit
                                  │            │    reset janela
                                  │            │
                                  ▼            ▼
                               InferenceResult(
                                 anomaly_score,
                                 anomaly_map,
                                 drift_result,
                                 adapted
                               )
```

---

## 9. Comandos de linha de comando

### Treinar um modelo numa categoria

```bash
python main.py train \
    --category bottle \
    --data_root data/mvtec_anomaly_detection \
    --save_dir checkpoints/bottle
```

**O que o comando faz internamente:**
1. Carrega as 209 imagens de `data/mvtec_anomaly_detection/bottle/train/good/`
2. Para cada imagem: extrai features das 3 camadas concatenadas (PaDiM) e por camada (DriftDetector)
3. Ajusta 3136 Gaussianas multivariadas para o PaDiM (leva ~2 min em CPU)
4. Ajusta 3 Gaussianas de imagem para o DriftDetector (instantâneo)
5. Calibra o limiar de drift automaticamente (99º percentil)
6. Guarda 3 ficheiros: `checkpoints/bottle/padim.pt`, `detector.pt`, `adapter.pt`

**Saída esperada:**
```
[Pipeline] Training on 209 images from data/mvtec_anomaly_detection/bottle/train/good
  [DriftDetector] layer1 (textura/iluminacao): Gaussiana ajustada, N=209, D=32
  [DriftDetector] layer2 (estrutura/geometria): Gaussiana ajustada, N=209, D=32
  [DriftDetector] layer3 (semantica/padrao): Gaussiana ajustada, N=209, D=32
  [DriftDetector] Limiar auto-calibrado (99.0º percentil): 0.4998
Fitting Gaussians: 100%|████████| 7/7 [00:18<00:00]
[PaDiM] Fitted 3136 spatial positions, D=100, n_imgs=209
[Pipeline] Training complete.
[Pipeline] Saved all components → checkpoints/bottle/
```

---

### Rodar inferência em imagens de teste

```bash
python main.py infer \
    --category bottle \
    --data_root data/mvtec_anomaly_detection \
    --load_dir checkpoints/bottle \
    --results_csv results/bottle_results.csv
```

**Saída por imagem:**
```
[OK   ] anomaly=12.34  drift=0.38(thr=0.50)  [layer1=0.31  layer2=0.39  layer3=0.44]
  adapted=False  | good_001.png

[DRIFT] anomaly=60.79  drift=1.17(thr=0.50)  [layer1=0.66  layer2=1.43  layer3=1.43]
  -> layer1 (textura/iluminacao); layer2 (estrutura/geometria); layer3 (semantica/padrao)
  adapted=False  | broken_large_010.png

[DRIFT] anomaly=98.31  drift=0.68(thr=0.50)  [layer1=0.48  layer2=0.72  layer3=0.85]
  -> layer2 (estrutura/geometria); layer3 (semantica/padrao)
  adapted=True   | broken_large_014.png   ← adaptação executada aqui
```

**Interpretar os campos:**
- `[OK / DRIFT]` — resultado da janela deslizante (drift acumulado)
- `anomaly=60.79` — score de anomalia PaDiM (maior = mais anômalo)
- `drift=1.17(thr=0.50)` — score de drift combinado vs. limiar
- `[layer1=0.66  layer2=1.43  layer3=1.43]` — distância por camada
- `-> layer2 ...; layer3 ...` — camadas que excederam o limiar individualmente
- `adapted=True` — modelo foi adaptado nesta chamada

---

### Treinar e inferir de uma só vez

```bash
python main.py run \
    --category bottle \
    --data_root data/mvtec_anomaly_detection \
    --save_dir checkpoints/bottle \
    --results_csv results/bottle_results.csv
```

---

### Testar a detecção de drift com dados reais do MVTec

```bash
python experimentos/test_drift.py \
    --category bottle \
    --data_root data/mvtec_anomaly_detection \
    --window_size 5 \
    --max_per_defect 20 \
    --plot
```

Este script usa as imagens defeituosas do MVTec como proxy para mudança de distribuição. Não é drift temporal real, mas permite validar que o sistema distingue claramente imagens normais de imagens defeituosas nos features intermediários.

**Saída:**
```
[1/4] Construindo referência com 209 imagens normais...
  Limiar combinado: 0.4998

[2/4] Fase NORMAL: 20 imagens do conjunto de treino...
  Score combinado: média=0.389   max=0.512
  Alarmes de drift (falsos positivos): 0/20      ← zero falsos positivos

[3/4] Fase DRIFT: defeitos disponíveis → ['broken_large', 'broken_small', 'contamination']
  Defeito: [broken_large]  (20 imagens)
    Score combinado: média=1.078   max=1.831
    Alarmes de drift: 15/20  (75%)
      layer1: média=0.758  acima-do-limiar=12/20
      layer2: média=0.951  acima-do-limiar=15/20
      layer3: média=1.524  acima-do-limiar=15/20

[4/4] Resumo comparativo
  NORMAL (treino)    score médio=0.389   drift= 0%
  broken_large       score médio=1.078   drift=73%
  broken_small       score médio=0.635   drift=73%
  contamination      score médio=0.944   drift=73%

  [CONCLUSÃO] O sistema DETECTA separação entre normais e defeituosos.
```

---

## 10. Simulação de drift industrial

```bash
python experimentos/simulate_drift.py \
    --category bottle \
    --data_root data/mvtec_anomaly_detection \
    --drift_types illumination blur noise rotation darkening combined \
    --imgs_per_phase 20 \
    --window_size 8 \
    --plot \
    --results_csv results/bottle/drift_simulation_bottle.csv
```

### O que são as fases do stream

O script gera um stream com 4 fases de intensidade crescente, aplicando transformações sobre imagens normais (good/):

```
Fase 0 — normal       (α = 0.00)  imagem original sem modificação
Fase 1 — drift_leve   (α = 0.30)  30% da intensidade máxima
Fase 2 — drift_medio  (α = 0.60)  60% da intensidade máxima
Fase 3 — drift_severo (α = 1.00)  intensidade máxima
```

### Tipos de drift e o que simulam

| Tipo | Transformação aplicada | Causa industrial real |
|------|------------------------|----------------------|
| `illumination` | Brilho ×2.5, contraste ×1.8 | Substituição de lâmpadas halógenas por LED |
| `darkening` | Escurecimento progressivo até 30% | Degradação/sujidade na fonte de luz |
| `blur` | Desfoque gaussiano até raio=4px | Sujidade ou arranhão na lente da câmara |
| `noise` | Ruído gaussiano aditivo σ até 60 | Degradação do sensor CCD/CMOS |
| `rotation` | Rotação até 15° | Variação de posicionamento na esteira |
| `combined` | Todos os tipos simultâneos | Deterioração geral do equipamento |

### Como interpretar o gráfico gerado (`results/drift_simulation_bottle.png`)

O gráfico tem 3 linhas (uma por camada) × 6 colunas (uma por tipo de drift). Cada gráfico mostra a distância de Mahalanobis média nas 4 fases. A linha a tracejado vermelho é o limiar de drift.

Quando a curva de uma camada sobe acima da linha vermelha numa fase, significa que **essa camada detetou esse tipo de drift nessa intensidade**.

---

## 11. Resultados experimentais

Os resultados válidos são os da versão 3 da dissertação, obtidos com `experimentos/eval_comparacao_homogenea.py` nas 15 categorias do MVTec AD e nas 12 do VisA, com uma única configuração e imagens de avaliação separadas das de calibração. Em resumo:

| Indicador | MVTec AD | VisA |
|---|---|---|
| `layer1` dominante nas perturbações fotométricas (combinações categoria × tipo) | 98,7% | 90,0% |
| `layer1` dominante na rotação | 33,3% | 16,7% |
| Acerto da natureza da perturbação por imagem, desvio severo | 91,5% | 90,2% |
| Acurácia balanceada, desvio severo (classificador trivial: 50%) | 80,6% | 89,5% |
| Acurácia balanceada na fase leve quando alguma camada passa do seu percentil 99 | 88,2% | 83,6% |

No teste semântico (imagens normais de outras categorias), a `layer3` dominou em apenas 9,4% das imagens, o que refuta a leitura ingênua de que a camada mais profunda sinaliza mudança semântica.

As tabelas que ocupavam esta seção vinham do protocolo inicial, em que as imagens normais do fluxo eram as próprias imagens de treino e o 0% de falsos positivos era estrutural. Elas continuam no histórico do repositório, e a nota de revisão da versão 2 da dissertação explica as correções.

---

## 12. Parâmetros e configurações

| Parâmetro | Padrão | Descrição |
|-----------|--------|-----------|
| `--backbone` | `resnet18` | Backbone CNN. `resnet18` (maior precisão) ou `mobilenet_v2` (mais rápido) |
| `--img_size` | `224` | Tamanho de entrada da imagem (pixels, quadrado) |
| `--feat_size` | `56` | Resolução espacial do mapa de features. Reduzir para economizar memória |
| `--reduce_dim` | `100` | Dimensão da projeção aleatória no PaDiM (menos = mais rápido, menos preciso) |
| `--proj_dim` | `32` | Dimensão da projeção por camada no DriftDetector |
| `--window_size` | `30` | Tamanho da janela deslizante. Menor = detecta drift mais rápido mas mais falsos positivos |
| `--adapt_every` | `10` | Executar adaptação após cada N eventos de drift |
| `--cuda` | off | Usar GPU se disponível |

---

## 13. Otimização para edge devices

### Jetson Nano (4 GB RAM, GPU Maxwell)

```bash
python main.py run \
    --category bottle \
    --backbone resnet18 \
    --feat_size 28 \
    --reduce_dim 50 \
    --proj_dim 16 \
    --window_size 20 \
    --cuda \
    --data_root data/mvtec_anomaly_detection
```

### Raspberry Pi 4 / CPU-only

```bash
python main.py run \
    --category bottle \
    --backbone mobilenet_v2 \
    --feat_size 28 \
    --reduce_dim 50 \
    --proj_dim 16 \
    --window_size 20 \
    --data_root data/mvtec_anomaly_detection
```

### Tabela de trade-offs

| Configuração | RAM (treino) | RAM (inferência) | Velocidade inf. | Precisão |
|---|---|---|---|---|
| `feat_size=56, reduce_dim=100` | ~1.2 GB | ~400 MB | ~0.8s/img | alta |
| `feat_size=28, reduce_dim=50`  | ~350 MB | ~120 MB | ~0.3s/img | boa |
| `mobilenet_v2, feat_size=28`   | ~200 MB | ~80 MB  | ~0.15s/img | adequada |

---

## 14. Referências

**[1] PaDiM (método base)**
> DEFARD, Thomas et al. *PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization*. International Conference on Pattern Recognition (ICPR), 2021.
> ArXiv: https://arxiv.org/abs/2011.08785

**[2] Drift via features intermediárias (motivação do DriftDetector)**
> LI, Weifeng et al. *A drift detection method for industrial images based on a defect segmentation model*. Knowledge-Based Systems, 2024.

**[3] EWC — anti-catastrophic forgetting**
> KIRKPATRICK, James et al. *Overcoming catastrophic forgetting in neural networks*. PNAS, 2017.
> ArXiv: https://arxiv.org/abs/1612.00796

**[4] Survey concept drift em imagens**
> TRAN, Quang-Tien et al. *Concept drift detection in image data stream: a survey on current literature, limitations and future directions*. Artificial Intelligence Review, 2025.

**[5] Edge efficiency para anomaly detection**
> BARUSCO, Manuel et al. *PaSTe: Improving the Efficiency of Visual Anomaly Detection at the Edge*. arXiv, 2024.

**[6] Dataset de avaliação**
> BERGMANN, Paul et al. *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*. CVPR, 2019.
> Dataset: https://www.mvtec.com/company/research/datasets/mvtec-ad

**[7] DriftLens (sistema não supervisionado comparável)**
> GRECO, Salvatore et al. *Unsupervised Concept Drift Detection from Deep Learning Representations in Real-time*. IEEE Transactions on Knowledge and Data Engineering, 2025.

**[8] Implementação de referência do PaDiM**
> Repositório original: https://github.com/xiahaifeng1995/PaDiM-Anomaly-Detection-Localization-master
> Anomalib (Intel): https://github.com/openvinotoolkit/anomalib/tree/main/src/anomalib/models/padim
