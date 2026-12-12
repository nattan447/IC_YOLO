# Reconhecimento de Objetos em Imagens Astronômicas usando YOLO (IC_YOLO)

Este repositório reúne o código-fonte, notebooks, scripts de pré-processamento, rotinas de treinamento e arquivos de configuração desenvolvidos no projeto de Iniciação Científica **Reconhecimento de objetos em imagens astronômicas usando YOLO** (Processo FAPESP `2026/00015-8`), realizado no Instituto de Matemática e Estatística da Universidade de São Paulo (IME-USP), no âmbito do grupo de pesquisa **AstroYOLO**.

O projeto investiga a detecção e classificação morfológica automatizada de galáxias — com foco nas classes **REX** (*Round Exponential*) e **DEV** (*de Vaucouleurs*), além de um experimento complementar de separação **PSF vs. NÃO-PSF** — em imagens FITS multiespectrais de 4 bandas (`g`, `r`, `i`, `z`) do **DESI Legacy Imaging Surveys (DR10 South)**, utilizando modelos da família **YOLO** (YOLOv8, YOLO11 e YOLO26-OBB).

---

## Estrutura do Repositório

```text
IC_YOLO/
├── get_data_datalab.ipynb   # Download automatizado dos 112 bricks (bandas g, r, i, z, invvar e catálogos Tractor) do Legacy Survey DR10
├── data_processing.ipynb    # Versão interativa (Jupyter Notebook) do pipeline de pré-processamento e geração de stamps
├── data_processing.py       # Script Python consolidado do pipeline completo (DECaLS 4 canais, mascaramento, balanceamento e HBB/OBB)
├── train.ipynb              # Notebook inicial de treinamento e inspeção de tensores multiespectrais
├── train.py                 # Script principal de treinamento e validação (configurado para YOLO26n-OBB em 4 canais)
├── gerate_predictions.py    # Inferência sobre o conjunto de validação para gerar predições (.txt) usadas na mineração de falsos positivos
├── minarete_noise.py        # Rotina de Hard Negative Mining (HNM): cruza predições vs. gabarito via IoU (Shapely) e injeta falsos positivos como classe 2 (N)
├── galaxy_data.yaml         # Configuração do dataset Ultralytics (caminhos de treino/validação, channels: 4 e mapeamento de classes)
├── environment.yml          # Especificação completa do ambiente Conda (yolo_novo) para reprodutibilidade
├── .gitignore               # Regras de exclusão de dados pesados (data/, runs/), pesos (*.pt), segredos (.env) e checkpoints
├── LICENSE                  # Licença GNU General Public License v3.0 (GPL-3.0)
├── data/                    # (Ignorado no Git) Dados astronômicos brutos e recortes processados (criado ao rodar o pipeline)
│   ├── raw/images/dr10/south/<prefixo>/<brickname>/
│   │   ├── legacysurvey-<brick>-image-{g,r,i,z}.fits.fz   # Imagens coadicionadas por banda
│   │   ├── legacysurvey-<brick>-invvar-{g,r,i,z}.fits.fz  # Mapas de variância inversa por banda
│   │   └── tractor-<brick>.fits                           # Catálogo fotométrico e morfológico Tractor
│   └── processed/stamps/
│       ├── images/{train,validation}/                     # Recortes multiespectrais 640×640 (.tiff de 4 canais ou .png)
│       └── labels/{train,validation}/                     # Anotações YOLO (.txt) no formato HBB ou OBB
└── runs/                    # (Ignorado no Git) Saídas geradas automaticamente pelo Ultralytics (pesos, gráficos, métricas e logs)
    ├── detect/              # Experimentos de detecção horizontal (HBB): train..train-19 e val..val-19
    └── obb/                 # Experimentos de detecção orientada (OBB): train..train-3, val..val-3 e predict..predict-4
```

### Repositório Histórico Complementar
- Etapas intermediárias do desenvolvimento (junho a agosto de 2026) também estão preservadas em [nattan447/projetoYOLO](https://github.com/nattan447/projetoYOLO).

---

## Pré-requisitos e Instalação do Ambiente

Recomenda-se o uso de uma GPU NVIDIA com suporte a **CUDA** e **Miniconda/Anaconda**.

1. **Clone o repositório:**
   ```bash
   git clone https://github.com/nattan447/IC_YOLO.git
   cd IC_YOLO
   ```

2. **Crie e ative o ambiente Conda a partir de `environment.yml`:**
   ```bash
   conda env create -f environment.yml
   conda activate yolo_novo
   ```

3. **Instale/verifique dependências adicionais usadas no treinamento OBB e HNM (caso necessário):**
   ```bash
   pip install ultralytics shapely opencv-python astropy pandas
   ```

---

## Como Executar o Projeto (Passo a Passo)

### Etapa 1 — Download dos Dados do Legacy Survey DR10
Execute o notebook `get_data_datalab.ipynb` (via Jupyter Lab/Notebook ou VS Code). Ele baixa automaticamente os 112 *bricks* selecionados do **Legacy Survey DR10 South** (bandas `g, r, i, z`, mapas `invvar` e catálogos `tractor-*.fits`) para `data/raw/images/dr10/south/`.

- Downloads já existentes e íntegros (> 1 KB) são pulados automaticamente.
- A partição entre treinamento (95 *bricks*) e validação (17 *bricks*) é feita estritamente por *brick* na etapa seguinte para evitar vazamento de dados (*data leakage*).

### Etapa 2 — Pré-processamento e Geração dos Stamps
Execute o script de pré-processamento:

```bash
python data_processing.py
```
*(Alternativamente, execute as células em `data_processing.ipynb` para inspeção passo a passo.)*

O pipeline realiza automaticamente:
1. **Transformação fotométrica multiespectral (`decals_multispectral`):** aplica escalas físicas fixas por banda (`g: 6.0`, `r: 3.4`, `i: 1.0`, `z: 2.2`) e compressão não linear `arcsinh` (`m = 0.03`, `Q = 20.0`), convertendo para 4 canais `uint8` (`.tiff`).
2. **Mascaramento de fontes não-alvo (`mask_non_target_objects`):** substitui estrelas (`PSF`, com raio dinâmico por magnitude `mag_r`) e galáxias fora das classes-alvo pela mediana do fundo do céu canal a canal.
3. **Filtragem de qualidade e balanceamento:** padroniza a coluna `type_clean`, aplica corte $\text{SNR}_r > 10$, remove sub-objetos sobrepostos via bitmask `SUB_BLOB` (`maskbits & 2**16 == 0`) e aplica *undersampling* controlado de até **3 REX : 1 DEV** apenas no conjunto de treinamento (`balance_classes_cat`), mantendo a validação na distribuição natural.
4. **Fatiamento e geração de anotações (`gera_stamps`):** gera recortes de `640 × 640` pixels com sobreposição de `128` pixels (3.990 *stamps* de treino e 714 de validação) e salva os rótulos no formato HBB (`build_bounding_boxes_stamp`) ou OBB (`build_obb_boxes_stamp`).

### Etapa 3 — Configuração do Dataset (`galaxy_data.yaml`)
Verifique se `galaxy_data.yaml` corresponde às classes e à tarefa desejadas antes de iniciar o treinamento:

```yaml
path: ./data/processed/stamps
train: images/train
val: images/validation
channels: 4
names:
  0: REX
  1: DEV
  # 2: N   # Ative apenas se for executar o experimento com Hard Negative Mining (minarete_noise.py)
```

> **Atenção:** para treinar o modelo padrão de 2 classes (`REX` e `DEV`), remova ou comente a linha `2: N` em `galaxy_data.yaml`.

### Etapa 4 — Treinamento e Validação do Modelo YOLO
Para executar o treinamento principal (YOLO26n-OBB em 4 canais, 170 épocas, `imgsz=640`, `cls=2.0`, `mosaic=0.0`, `flipud=0.5`, `degrees=90.0` e validação em `iou=0.4`):

```bash
python train.py
```

Os resultados (pesos `best.pt` e `last.pt`, séries de métricas `results.csv`, curvas PR/F1, matrizes de confusão e lotes visuais de validação) serão salvos automaticamente em `runs/obb/train*/` (ou `runs/detect/train*/` para modelos HBB).

### Etapa 5 (Opcional) — Fluxo Experimental de Hard Negative Mining (HNM)
Caso deseje reproduzir o experimento de mineração de falsos positivos como terceira classe explícita (`N`):

1. Ajuste o caminho dos pesos em `gerate_predictions.py` e execute:
   ```bash
   python gerate_predictions.py
   ```
2. Ajuste os diretórios `DIR_GABARITO` e `DIR_PREDICOES` em `minarete_noise.py` e execute:
   ```bash
   python minarete_noise.py
   ```
3. Certifique-se de incluir `2: N` em `galaxy_data.yaml` e execute `python train.py`.

---

## Resumo dos Principais Resultados Experimentais

| Experimento | Arquitetura | Canais | Configuração Principal | Precisão | Revocação | mAP@50 | mAP@50-95 |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| Exp. 8 (`detect/train-8`) | YOLOv8n | 3 (RGB) | 256×256 + padding preto | 0,4359 | 0,6046 | 0,4726 | 0,3375 |
| Exp. 9 (`detect/train-9`) | YOLOv8n | 3 (RGB) | DECaLS `arcsinh`, 640 nativo | 0,5357 | 0,6441 | 0,5857 | 0,2665 |
| Exp. 11 (`detect/train-11`) | YOLOv8n | 4 (`griz`) | DECaLS 4 canais, 150 épocas | 0,6041 | 0,7017 | 0,6735 | 0,3289 |
| Exp. 10 (`detect/train-10`) | YOLOv8n | 4 (`griz`) | 4 canais, `cls=2.0`, rot/flip, `mosaic=0` | 0,6245 | 0,7054 | 0,6920 | 0,4044 |
| Exp. 15 (`detect/train-15`) | YOLOv8n | 4 (`griz`) | Máscara v2.0, `mosaic=0.5`, `iou=0.4` | 0,6932 | 0,6702 | 0,6987 | 0,3468 |
| Exp. 18 (`detect/train-18`) | YOLOv8n | 4 (`griz`) | Máscara v2.0, `mosaic=0.0`, `iou=0.4` | 0,6799 | 0,6814 | 0,6853 | 0,4079 |
| **Exp. 20 (`obb/train-2`)** | **YOLO26n-OBB** | **4 (`griz`)** | **OBB (REX/DEV), máscara v2.0, `mosaic=0`** | **0,6879** | **0,7013** | **0,7227** | **0,6127** |
| Exp. 21 (`obb/train`) | YOLO26n-OBB | 4 (`griz`) | OBB + HNM classe explícita `N` (3 classes) | 0,5397 | 0,5351 | 0,5461 | 0,4422 |
| Exp. 19 (`detect/train-19`) | YOLOv8n | 4 (`griz`) | Separação `PSF` vs. `NÃO-PSF` (másc. v2) | 0,7457 | 0,8331 | 0,8572* | 0,4602 |

*\*No Exp. 19, a curva PR no melhor peso (`best.pt`) atingiu AP@50 de 0,769 (PSF), 0,819 (NÃO-PSF) e média de 0,794, com F1 máximo de 0,74 em `conf = 0,100`.*

---

## Créditos e Financiamento

- **Bolsista:** Nattan Ferreira da Silva
- **Orientadora:** Profa. Dra. Nina Sumiko Tomita Hirata (IME-USP)
- **Financiamento:** Fundação de Amparo à Pesquisa do Estado de São Paulo (FAPESP) — Processo `2026/00015-8`
- **Dados Astronômicos:** [DESI Legacy Imaging Surveys (DR10)](https://www.legacysurvey.org/dr10/)
- **Licença:** Este projeto é distribuído sob a licença [GPL-3.0](LICENSE).
