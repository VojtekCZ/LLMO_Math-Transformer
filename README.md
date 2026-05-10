# 🧮 Math Transformer – Digitální Kalkulačka

> **Semestrální projekt** | Kurz: Large Language Models | Větev A  
> Cíl: naučit Transformer model sčítat dvě čísla **čistě z textu** – bez znalosti matematiky.

---

## 📋 Obsah

1. [Co projekt dělá](#-co-projekt-dělá)
2. [Jak to funguje – intuice](#-jak-to-funguje--intuice)
3. [Struktura projektu](#-struktura-projektu)
4. [Instalace a spuštění](#-instalace-a-spuštění)
5. [Blok 1 – Importy a konfigurace](#blok-1--importy-a-konfigurace)
6. [Blok 2 – Tokenizace](#blok-2--tokenizace)
7. [Blok 3 – Generování datasetu](#blok-3--generování-datasetu)
8. [Blok 4 – Dataset a DataLoader](#blok-4--dataset-a-dataloader)
9. [Blok 5 – Model (Transformer)](#blok-5--model-transformer)
10. [Blok 6 – Trénink](#blok-6--trénink)
11. [Blok 7 – Vizualizace](#blok-7--vizualizace)
12. [Blok 8 – Evaluace a Inference](#blok-8--evaluace-a-inference)
13. [Blok 9 – Analýza výsledků](#blok-9--analýza-výsledků)
14. [Blok 10 – Interaktivní kalkulačka](#blok-10--interaktivní-kalkulačka)
15. [Výsledky](#-výsledky)
16. [Klíčový trik: Reverse Input](#-klíčový-trik-reverse-input)
17. [Experimentování](#-experimentování)

---

## 🎯 Co projekt dělá

Model se naučí ze **80 000 příkladů sčítání** (jako `123 + 45 = 168`) predikovat výsledek tak, jako by četl text – **nevíme, že existuje operátor `+`**, model se to naučí sám z dat.

```
Vstup:   "123 + 45 ="
Výstup:  "168"
```

Model přitom **nikdy nevidí** klasický algoritmus sčítání. Vzory si odvodí sám z tisíců příkladů.

---

## 💡 Jak to funguje – intuice

Představ si, že učíš dítě sčítat jen tím, že mu ukážeš 80 000 příkladů se správnými výsledky. Nikdy mu neřekneš "sčítej od jednotek". Dítě si vzory samo odvodí. Transformer funguje stejně.

```
Ukázky z tréninku:
  "4 + 3 ="    →  "7"
  "32 + 69 ="  →  "101"
  "123 + 45 =" →  "168"
  ... (80 000 příkladů)
```

Po tréninku model správně odpoví i na příklady, které nikdy neviděl.

---

## 📁 Struktura projektu

```
math_transformer/
├── math_transformer.ipynb   # hlavní notebook (spusť tenhle)
├── best_model.pt            # uložené váhy nejlepšího modelu (vygeneruje se)
└── README.md                # tento soubor
```

Notebook je rozdělen do **12 sekcí** (buněk), které na sebe navazují:

```
Sekce 1  →  Importy & CONFIG
Sekce 2  →  Tokenizace (text → čísla)
Sekce 3  →  Generování 80 000 příkladů
Sekce 4  →  Dataset & DataLoader
Sekce 5  →  Definice Transformer modelu
Sekce 6  →  Trénink (30 epoch)
Sekce 7  →  Graf průběhu loss
Sekce 8  →  Evaluace (accuracy)
Sekce 9  →  Analýza podle délky čísel
Sekce 10 →  Interaktivní kalkulačka ← ZDE ZADÁVÁŠ SVÉ PŘÍKLADY
Sekce 11 →  Vysvětlení reverse triku
Sekce 12 →  Shrnutí
```

---

## ⚙️ Instalace a spuštění

```bash
# 1. Klonuj repozitář
git clone https://github.com/tvuj-username/math-transformer.git
cd math-transformer

# 2. Nainstaluj závislosti
pip install torch numpy matplotlib tqdm jupyter

# 3. Spusť notebook
jupyter notebook math_transformer.ipynb
```

> **Požadavky:** Python 3.10+, PyTorch 2.0+  
> GPU není nutná – na CPU zvládne trénink cca za 10–20 minut.

---

## Blok 1 – Importy a konfigurace

### Co dělá

Načte všechny potřebné knihovny a definuje "knoflíky" pro celý projekt.

### Kód a vysvětlení

```python
import torch               # PyTorch – základ pro neuronové sítě
import torch.nn as nn      # nn = neural network, hotové stavební bloky (vrstvy)
import torch.optim as optim  # optimizátory (Adam, SGD...)
from torch.utils.data import Dataset, DataLoader  # práce s daty
import random              # generování náhodných čísel
import numpy as np         # matice a numerické výpočty
import math                # základní math (log, sqrt...)
import matplotlib.pyplot as plt  # kreslení grafů
from tqdm import tqdm      # progress bar při trénování
```

**Proč `as nn`, `as np`, `as plt`?**  
Jsou to konvence (zkratky) celé komunity. Kdybys napsal `torch.nn.Linear`, musíš psát `torch.nn` pořád. S `import torch.nn as nn` stačí `nn.Linear`.

```python
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
```

**Seed = zárodek náhody.** Počítač generuje "pseudonáhodná" čísla pomocí vzorce – pokud vzorec začne od stejného čísla (seed), dostaneš pokaždé **stejná** náhodná čísla. Díky tomu jsou výsledky reprodukovatelné.

```
Bez seed:  spustíš kód → jiné výsledky každý den
Se seed 42: spustíš kód → vždy stejné výsledky → kolega ověří tvé výsledky
```

Číslo 42 je jen konvence (odkaz na knihu Stopařův průvodce po galaxii 😄).

```python
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

PyTorch umí počítat na **CPU** (procesor) nebo **GPU** (grafická karta).  
- GPU je u trénování sítí 10–100× rychlejší  
- `torch.cuda.is_available()` vrátí `True` pokud máš NVIDIA GPU s CUDA  
- Bez GPU použijeme CPU – pro tento projekt to stačí

```python
CONFIG = {
    'num_samples'   : 80_000,   # kolik příkladů vygenerujeme
    'max_digits'    : 5,        # max číslic na jedno číslo (1–99999)
    'train_ratio'   : 0.8,      # 80% dat na trénink
    'val_ratio'     : 0.1,      # 10% na validaci, zbývá 10% na test
    'reverse_input' : True,     # klíčový trik – viz sekce níže
    'reverse_output': True,
    'd_model'       : 128,      # velikost vektorů v modelu
    'nhead'         : 4,        # počet attention hlav
    'num_encoder_layers': 3,
    'num_decoder_layers': 3,
    'dim_feedforward': 256,
    'dropout'       : 0.1,
    'batch_size'    : 256,      # kolik příkladů zpracujeme najednou
    'epochs'        : 30,       # kolikrát projdeme celý dataset
    'lr'            : 3e-4,     # learning rate = 0.0003
    'max_seq_len'   : 20,
}
```

**CONFIG slovník** = všechny parametry na jednom místě. Proč?  
Kdybys měl `80_000` napsáno přímo v kódu na 5 místech, musíš při změně hledat 5 míst. Takhle změníš jen 1. `80_000` = `80000` (podtržítko je jen pro čitelnost).

---

## Blok 2 – Tokenizace

### Co dělá

**Tokenizace** = převod textu na čísla. Model nerozumí písmenům, rozumí jen číslům.

### Příklad

```
Text:  "1 + 2 ="
Tokeny: [4, 15, 13, 15, 5, 15, 14]
         1  sp  +   sp  2  sp   =
```

### Kód a vysvětlení

```python
class CharTokenizer:
    def __init__(self):
        special = ['<pad>', '<sos>', '<eos>']
        chars   = list('0123456789+= ')
        vocab   = special + chars
```

Definujeme **slovník (vocabulary)** – seznam všech symbolů, které model zná:

| Token | Index | Význam |
|-------|-------|--------|
| `<pad>` | 0 | Výplňový token – doplňuje kratší sekvence na stejnou délku |
| `<sos>` | 1 | Start Of Sequence – říká "teď začni generovat výsledek" |
| `<eos>` | 2 | End Of Sequence – říká "tady skonči" |
| `0` | 3 | Číslice nula |
| `1` | 4 | Číslice jedna |
| ... | ... | ... |
| `+` | 13 | Operátor plus |
| `=` | 14 | Rovná se |
| ` ` | 15 | Mezera |

```python
        self.char2idx = {c: i for i, c in enumerate(vocab)}
        self.idx2char = {i: c for c, i in self.char2idx.items()}
```

Vytvoříme **dva slovníky** (jsou to zrcadla):
- `char2idx` – z písmena na číslo: `{'1': 4, '+': 13, ...}`
- `idx2char` – opačný směr: `{4: '1', 13: '+', ...}`

```python
    def encode(self, text: str) -> list[int]:
        return [self.char2idx[c] for c in text]
```

**Encode** = text → čísla. Pro každý znak v textu vrátíme jeho index.

```
"12 =" → [4, 5, 15, 14]
  1  2  sp  =
```

```python
    def decode(self, ids: list[int]) -> str:
        result = []
        for i in ids:
            if i == self.EOS:
                break          # zastavíme se na <eos>
            if i not in (self.PAD, self.SOS):
                result.append(self.idx2char[i])  # přeskočíme speciální tokeny
        return ''.join(result)
```

**Decode** = čísla → text. Speciální tokeny (`<pad>`, `<sos>`) přeskočíme, na `<eos>` se zastavíme.

```
[1, 4, 9, 11, 2, 0, 0] → "168"
 sos 1  6   8  eos pad pad
      ↑_________↑  stop zde
```

---

## Blok 3 – Generování datasetu

### Co dělá

Vygeneruje 80 000 unikátních příkladů sčítání v podobě `(vstup, výstup)`.

### Kód a vysvětlení

```python
def generate_addition_sample(max_digits, reverse_input, reverse_output):
    d1 = random.randint(1, max_digits)  # délka prvního čísla: 1–5 číslic
    d2 = random.randint(1, max_digits)  # délka druhého čísla: 1–5 číslic
```

Proč náhodná délka? Chceme aby model uměl sčítat **čísla různých délek**, ne jen třímístná s třímístnými.

```python
    a = random.randint(10**(d1-1) if d1 > 1 else 0, 10**d1 - 1)
    b = random.randint(10**(d2-1) if d2 > 1 else 0, 10**d2 - 1)
```

Proč `10**(d1-1)`? Chceme d1-ciferné číslo, tedy:
- 1 číslice: rozsah `0–9`
- 2 číslice: rozsah `10–99` (ne 01 – to je jen jednociferné s nulou)
- 3 číslice: rozsah `100–999`

```
d1=3 → random.randint(10**(3-1), 10**3 - 1) = random.randint(100, 999)
```

```python
    c = a + b   # správný výsledek (Python umí sčítat, model se to teprve učí)
```

```python
    src_a = str(a)[::-1] if reverse_input else str(a)
    src_b = str(b)[::-1] if reverse_input else str(b)
    tgt   = str(c)[::-1] if reverse_output else str(c)
```

`str(a)[::-1]` otočí string pozpátku. `[::-1]` = Python slice s krokem -1 (čítej od konce).

```
str(123)       = "123"
str(123)[::-1] = "321"   ← přečteme pozpátku
```

```python
    src = f"{src_a} + {src_b} ="
    return src, tgt, a, b, c
```

F-string sestaví výsledný řetězec. Výstup funkce pro `a=123, b=45` s `reverse=True`:
```
src = "321 + 54 ="
tgt = "861"         (168 pozpátku)
```

```python
def generate_dataset(num_samples, max_digits, reverse_input, reverse_output):
    seen = set()    # množina – rychlé vyhledávání O(1)
    samples = []

    with tqdm(total=num_samples, desc='Generuji data') as pbar:
        while len(samples) < num_samples:
            src, tgt, a, b, c = generate_addition_sample(...)
            key = (a, b)           # dvojice čísel jako klíč
            if key not in seen:    # kontrola duplicity
                seen.add(key)
                samples.append((src, tgt))
                pbar.update(1)     # posunout progress bar o 1
```

`seen = set()` – **množina** zajistí, že každá dvojice `(a, b)` je v datasetu jen jednou. Kdyby byl stejný příklad dvakrát, model by se ho "memoroval" místo aby se naučil obecný vzor.

---

## Blok 4 – Dataset a DataLoader

### Co dělá

Zabalí data do formátu, který PyTorch umí dávkovat a podávat modelu.

### Analogie

- **Dataset** = šuplík s kartičkami (každá = jeden příklad)
- **DataLoader** = robot, který z šuplíku bere hromádky (batche) a podává je modelu

### Kód a vysvětlení

```python
class AdditionDataset(Dataset):
    def __getitem__(self, idx):
        src_str, tgt_str = self.samples[idx]
```

`__getitem__` = co se stane při `dataset[5]`. Python zavolá tuto metodu automaticky.

```python
        src_ids = tok.encode(src_str)           # text → čísla
        src_ids = src_ids[:self.max_src_len]    # ořezání na max délku
        src_pad = src_ids + [tok.PAD] * (self.max_src_len - len(src_ids))
```

Proč padding? Matice musí být **obdélníkové** – všechny sekvence v batchi musí mít stejnou délku.

```
Batch (4 příklady, max délka = 10):
  "4 + 3 ="     → [7, 15, 13, 15, 6, 15, 14,  0,  0,  0]   ← 3× PAD
  "321 + 54 ="  → [6, 5,  4,  15, 13, 15, 8, 7, 15, 14]    ← 0× PAD
  "1 + 1 ="     → [4, 15, 13, 15, 4,  15, 14,  0,  0,  0]   ← 3× PAD
```

```python
        tgt_in  = [tok.SOS] + tgt_ids    # decoder dostane na vstupu: <sos> 8 6 1
        tgt_out = tgt_ids + [tok.EOS]    # model má predikovat:        8 6 1 <eos>
```

Toto je **teacher forcing** – nejdůležitější tréninková technika:

```
Decoder input:   <sos>   8    6    1
Decoder output:    8     6    1  <eos>
                   ↑     ↑    ↑    ↑
              model má predikovat toto
```

Model dostane správnou odpověď posunutou o 1 – učí se předpovídat každý další znak.

```python
train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, num_workers=0)
```

- `batch_size=256` – model vidí 256 příkladů najednou (ne jeden po druhém)
- `shuffle=True` – data zamíchá před každou epochou (zabraňuje memorování pořadí)
- `num_workers=0` – kolik CPU vláken načítá data (0 = hlavní vlákno)

---

## Blok 5 – Model (Transformer)

### Architektura celého modelu

```
Vstup "321 + 54 ="
        ↓
   [Embedding]        každý znak → vektor 128 čísel
        ↓
   [Pos. Encoding]    přičteme informaci o pozici tokenu
        ↓
   ┌─────────────┐
   │  ENCODER    │    3 vrstvy – "přečti a pochop vstup"
   │  (3 vrstvy) │
   └──────┬──────┘
          │  memory (kontext celého vstupu)
   ┌──────▼──────┐
   │  DECODER    │    generuje "8" → "86" → "861" → <eos>
   │  (3 vrstvy) │
   └──────┬──────┘
          ↓
   [fc_out]            vektor 128 → logity pro 16 tokenů
          ↓
   [argmax]            vyber token s nejvyšší hodnotou
          ↓
   "861" → reverse → "168" ✅
```

### PositionalEncoding

```python
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=200, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
```

`nn.Module` = rodičovská třída pro všechny vrstvy PyTorche. `super().__init__()` zavolá její konstruktor – vždy nutné.

`nn.Dropout(0.1)` = náhodně "vypne" 10 % hodnot (nastaví na 0) během tréninku. Prevence overfittingu.

```python
        pe = torch.zeros(max_len, d_model)   # matice (200 × 128), plná nul
        pos = torch.arange(0, max_len).unsqueeze(1).float()
```

`torch.arange(0, 200)` = `[0, 1, 2, ..., 199]`  
`.unsqueeze(1)` přidá dimenzi: z `(200,)` udělá `(200, 1)` – potřebujeme pro násobení.

```python
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)   # sudé dimenze = sinus
        pe[:, 1::2] = torch.cos(pos * div)   # liché dimenze = cosinus
```

**Proč Positional Encoding?** Transformer zpracovává tokeny najednou – neví v jakém jsou pořadí! PE přidá každému tokenu "otisk" jeho pozice pomocí sin/cos vln:

```
Pozice 0: [ 0.00,  1.00,  0.00,  1.00, ... ]
Pozice 1: [ 0.84,  0.54,  0.10,  0.99, ... ]
Pozice 2: [ 0.91, -0.42,  0.20,  0.98, ... ]
```

Každá pozice má unikátní otisk → model vždy rozliší token na pozici 3 od tokenu na pozici 7.

```python
        pe = pe.unsqueeze(0)            # (200, 128) → (1, 200, 128)
        self.register_buffer('pe', pe)  # uloží jako fixní (nenaučitelný) parametr
```

`unsqueeze(0)` přidá batch dimenzi, aby PE šlo přičíst k batchi libovolné velikosti.  
`register_buffer` – PE je pevný vzorec, ne naučitelný parametr (nechceme ho trénovat).

```python
    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]   # přičteme PE ke každému tokenu
        return self.dropout(x)
```

Jednoduché přičtení:
```
Embedding tokenu '3' na pozici 0:
  [ 0.20, -0.50,  1.30, ... ]   ← embedding
+ [ 0.00,  1.00,  0.00, ... ]   ← PE pro pozici 0
= [ 0.20,  0.50,  1.30, ... ]   ← "token '3' NA pozici 0"
```

### MathTransformer

```python
class MathTransformer(nn.Module):
    def __init__(self, vocab_size, d_model, nhead, ...):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
```

`nn.Embedding` = velká tabulka: každý token (index 0–15) dostane svůj vektor délky 128. Na začátku náhodné, model se je naučí.

```
Token index 4 ('1'): [ 0.2, -0.5,  1.3, ... ]  ← 128 čísel
Token index 13 ('+'): [ 1.2, -0.8,  0.0, ... ]  ← jiných 128 čísel
```

`padding_idx=pad_idx` → PAD token má vždy vektor samých nul (nemá žádný obsah).

```python
        self.transformer = nn.Transformer(
            d_model=128,             # velikost vektorů
            nhead=4,                 # počet attention hlav
            num_encoder_layers=3,    # 3 vrstvy encoderu
            num_decoder_layers=3,    # 3 vrstvy decoderu
            dim_feedforward=256,     # velikost FFN uvnitř každé vrstvy
            dropout=0.1,
            batch_first=True,        # (batch, seq, feature) pořadí dimenzí
        )
```

**Multi-Head Attention s `nhead=4`:** Místo jednoho pohledu na vstup má model 4 paralelní "pohledy". Každý se může zaměřit na něco jiného:

```
Hlava 1: "soustřeď se na číselné hodnoty"
Hlava 2: "soustřeď se na pozice číslic"
Hlava 3: "soustřeď se na operátor"
Hlava 4: "soustřeď se na přenos (carry)"
```

Výsledky 4 hlav se zkombinují. Model se sám naučí co každá hlava dělá.

```python
        self.fc_out = nn.Linear(d_model, vocab_size)
```

**Finální lineární vrstva:** z vektoru 128 čísel → 16 čísel (logity pro každý token).

```
out: [ 0.2, -0.5, 1.3, ... ]  ← 128 čísel
      ↓ fc_out
logity: [-2.1, 0.3, 0.1, 5.2, -0.8, 0.9, ... ]  ← 16 čísel
                              ↑
                    token '8' má nejvyšší hodnotu → vybereme '8'
```

```python
    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
```

**Xavier inicializace:** nastaví počáteční váhy na "chytrá" náhodná čísla. Bez správné inicializace může trénink špatně startovat (váhy příliš velké/malé).

```python
    def make_pad_mask(self, seq):
        return seq == self.pad_idx   # True kde je PAD token
```

Maska paddingu – říká modelu "tyhle pozice jsou jen výplň, ignoruj je při attention".

```python
    def forward(self, src, tgt):
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_len, device=src.device)
```

**Causal maska** pro decoder – trojúhelníková matice zabraňuje vidět budoucí tokeny:

```
        pos0  pos1  pos2  pos3
pos0: [  ✅    🚫    🚫    🚫  ]  ← generuju pos0, vidím jen pos0
pos1: [  ✅    ✅    🚫    🚫  ]  ← generuju pos1, vidím pos0 a pos1
pos2: [  ✅    ✅    ✅    🚫  ]  ← generuju pos2, vidím pos0-2
pos3: [  ✅    ✅    ✅    ✅  ]  ← generuju pos3, vidím vše
```

Bez této masky by model při tréninku "podváděl" – koukl by na správnou odpověď dopředu.

```python
        src_emb = self.pos_enc(self.embedding(src) * math.sqrt(self.d_model))
        tgt_emb = self.pos_enc(self.embedding(tgt) * math.sqrt(self.d_model))
```

`* math.sqrt(128)` ≈ `* 11.3` – škálování embeddingů. Bez toho by PE (malé hodnoty) přebilo embeddingy. Technika z originálního paperu "Attention is All You Need".

```python
        out = self.transformer(src_emb, tgt_emb, tgt_mask=..., ...)
        return self.fc_out(out)
```

Celý průchod modelem. Výstup `out` má tvar `(batch, seq_len, 128)`, po `fc_out` dostaneme `(batch, seq_len, 16)` – logity pro každý token na každé pozici.

---

## Blok 6 – Trénink

### Co dělá

Opakovaně prochází tréninkovými daty a postupně zlepšuje váhy modelu.

### Kód a vysvětlení

```python
criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.PAD)
```

**Loss funkce** = měří jak moc se predikce liší od správné odpovědi.  
`ignore_index=PAD` → chyba na PAD tokenech se nepočítá.

```
Příklad:
  Predikce: [0.1, 0.1, 0.1, 0.1, 0.1, 9.0, ...]  ← token '8' má hodnotu 9.0
  Správně:  token '8' (index 11)
  → malá loss (predikce je správná)

  Predikce: [0.1, 0.1, 8.0, 0.1, 0.1, 0.1, ...]  ← token '2' má hodnotu 8.0
  Správně:  token '8' (index 11)
  → velká loss (predikce je špatná)
```

```python
optimizer = optim.Adam(model.parameters(), lr=3e-4)
```

**Adam optimizer** = algoritmus který mění váhy aby klesala loss.  
`lr=3e-4` = learning rate = jak velký krok při každé aktualizaci. `3e-4 = 0.0003`.

```python
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
```

**Scheduler** automaticky snižuje learning rate:  
- `patience=3` = počkej 3 epochy bez zlepšení  
- `factor=0.5` = pak vydělíme LR 2 (0.0003 → 0.00015)

Pomáhá modelu "jemně doladit" na konci tréninku.

```python
def run_epoch(loader, train=True):
    model.train() if train else model.eval()
```

- `model.train()` → zapne dropout (náhodné vypínání neuronů)
- `model.eval()` → vypne dropout (deterministický výstup)

```python
    for src, tgt_in, tgt_out in loader:
        logits = model(src, tgt_in)          # forward pass
        loss = criterion(
            logits.reshape(B * T, V),
            tgt_out.reshape(B * T)
        )
```

`reshape` sloučí batch a seq dimenze dohromady, protože CrossEntropyLoss očekává 2D vstup.

```python
        optimizer.zero_grad()                          # 1. vymaz staré gradienty
        loss.backward()                                # 2. backpropagace
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # 3. ořez gradienty
        optimizer.step()                               # 4. aktualizuj váhy
```

**4 povinné kroky** každé iterace:

| Krok | Co dělá | Proč |
|------|----------|------|
| `zero_grad()` | Vymaže gradienty | PyTorch je akumuluje, musíme je ručně nulovat |
| `loss.backward()` | Spočítá gradienty (backprop) | Každá váha dostane "jak moc přispěla k chybě" |
| `clip_grad_norm_` | Ořeže příliš velké gradienty | Prevence "explodujících gradientů" |
| `optimizer.step()` | Posune váhy o malý krok | Tím se model zlepší |

```python
for epoch in range(1, 31):
    train_loss = run_epoch(train_loader, train=True)
    val_loss   = run_epoch(val_loader,   train=False)

    if val_loss < best_val_loss:
        torch.save(model.state_dict(), 'best_model.pt')   # uložení nejlepšího modelu
```

`torch.save(model.state_dict(), ...)` uloží **všechny váhy** modelu do souboru `best_model.pt`. Umožní nám model načíst zpět bez nutnosti trénovat znovu.

---

## Blok 7 – Vizualizace

### Co dělá

Vykreslí graf průběhu loss během tréninku.

```python
plt.figure(figsize=(10, 4))
plt.plot(history['train_loss'], label='Train Loss', color='steelblue')
plt.plot(history['val_loss'],   label='Val Loss',   color='tomato')
```

Co hledáme v grafu:
- Obě křivky klesají → model se učí ✅
- Val loss klesá pomaleji než train loss → normální
- Val loss začne **stoupat** zatímco train loss klesá → overfitting ⚠️

---

## Blok 8 – Evaluace a Inference

### Co dělá

Načte nejlepší model a implementuje greedy dekódování pro generování výsledků.

### Kód a vysvětlení

```python
model.load_state_dict(torch.load('best_model.pt', map_location=DEVICE))
model.eval()
```

Načteme uložené váhy nejlepšího modelu (ten s nejnižší val_loss).

```python
@torch.no_grad()
def greedy_decode(src_str: str, max_len: int = 10) -> str:
```

`@torch.no_grad()` = dekorátor. Říká PyTorchi: "v téhle funkci netvoř výpočetní graf". Ušetří paměť a zrychlí inference (při generování nepotřebujeme backprop).

```python
    if CONFIG['reverse_input']:
        parts = src_str.split(' + ')
        a, b  = parts
        src_prepared = f"{a[::-1]} + {b[::-1]} ="
```

Vstup uživatele `"123 + 45"` se nejdřív reversuje na `"321 + 54 ="` – stejný formát jaký model viděl při tréninku.

```python
    memory = model.transformer.encoder(src_emb, src_key_padding_mask=src_pad_mask)
```

Encoder zpracuje celý vstup a vytvoří `memory` – "kontext" který decoder použije.

```python
    generated = [tok.SOS]       # začneme s <sos>
    for _ in range(max_len):
        ...
        next_token = logits.argmax(dim=-1).item()   # vyber token s nejvyšší hodnotou
        generated.append(next_token)
        if next_token == tok.EOS:
            break
```

**Greedy decoding** = autoregressivní generování:

```
Krok 1: input=[<sos>]              → predikuj → '8' → generated=[<sos>, '8']
Krok 2: input=[<sos>, '8']         → predikuj → '6' → generated=[<sos>, '8', '6']
Krok 3: input=[<sos>, '8', '6']    → predikuj → '1' → generated=[<sos>, '8', '6', '1']
Krok 4: input=[<sos>, '8', '6', '1'] → predikuj → <eos> → STOP
Výsledek: "861" → reverse → "168" ✅
```

`argmax` = index největší hodnoty v logit vektoru:
```
logity: [-2.1, 0.3, 0.1, 5.2, -0.8, 0.9, ...]
                              ↑
               argmax = 3 → token s indexem 3 → vybereme ho
```

```python
    if CONFIG['reverse_output']:
        result = result[::-1]    # "861" → "168"
```

Výsledek vrátíme zpět do normálního pořadí.

---

## Blok 9 – Analýza výsledků

### Co dělá

Testuje model na číslech různých délek a vytvoří sloupcový graf.

```python
results_by_len = {d: {'correct': 0, 'total': 0} for d in range(1, 6)}

for d in range(1, 6):          # d = počet číslic (1, 2, 3, 4, 5)
    for _ in range(200):       # 200 náhodných příkladů pro každou délku
        a = random.randint(10**(d-1) if d > 1 else 0, 10**d - 1)
        b = ...
        expected  = str(a + b)
        predicted = greedy_decode(f"{a} + {b}")
        results_by_len[d]['correct'] += (predicted == expected)  # True = 1, False = 0
```

`(predicted == expected)` vrátí `True` nebo `False`, které Python považuje za `1` nebo `0`. Sčítáním dostaneme počet správných odpovědí.

---

## Blok 10 – Interaktivní kalkulačka

### Co dělá

Uživatelské rozhraní pro testování modelu.

```python
def calculate(expression: str) -> str:
    expression = expression.replace('=', '').strip()   # "123 + 45 =" → "123 + 45"
    predicted  = greedy_decode(expression)              # zavolej model

    parts   = expression.split('+')
    a, b    = int(parts[0].strip()), int(parts[1].strip())
    correct = str(a + b)
    match   = '✅' if predicted == correct else '❌'
    print(f'{expression} = {predicted}   (správně: {correct}) {match}')
```

**Jak použít:**

```python
# Zapiš vlastní příklad do této buňky:
calculate("314 + 271")    # → "314 + 271 = 585   (správně: 585) ✅"

calculate("99999 + 1")    # → "99999 + 1 = 100000   (správně: 100000) ✅"
```

---

## 📊 Výsledky

Dosažené výsledky po 30 epochách trénování:

| Metrika | Hodnota |
|---------|---------|
| Dataset | 80 000 příkladů |
| Parametry modelu | 998 416 |
| Best Val Loss | 0.0000 |
| **Test Accuracy** | **100.00 %** |

### Accuracy podle délky čísel

| Délka číslic | Přesnost |
|---|---|
| 1 číslice (0–9) | 100 % |
| 2 číslice (10–99) | 100 % |
| 3 číslice (100–999) | 100 % |
| 4 číslice (1000–9999) | 100 % |
| 5 číslic (10000–99999) | 100 % |

### Ukázky z interaktivní kalkulačky

```
5 + 3 = 8            ✅
42 + 58 = 100         ✅
123 + 456 = 579       ✅
999 + 1 = 1000        ✅
12345 + 67890 = 80235 ✅
9999 + 9999 = 19998   ✅
314 + 271 = 585       ✅
```

---

## 🔄 Klíčový trik: Reverse Input

Největší vliv na výsledky mělo **obrácené pořadí číslic**. Sčítání probíhá od jednotek (zprava doleva). Když čísla otočíme, jednotky jsou hned na první pozici:

```
Normálně:   "1 2 3  +  4 5"
             ↑           ↑
             model musí nejdřív přečíst celé číslo
             než zjistí kde jsou jednotky (na konci)

Reversed:   "3 2 1  +  5 4"
             ↑     ↑
             jednotky jsou hned na pozici 0!

Transformer vidí:
  Pozice 0: 3 + 5 = 8   (jednotky)
  Pozice 1: 2 + 4 = 6   (desítky)
  Pozice 2: 1 + 0 = 1   (stovky)

Output: "8 6 1" → reverse zpět → "168" ✅
```

Attention mechanismus může snadno mapovat odpovídající ciferné řády, protože jsou vždy na **stejné relativní pozici**.

---

## 🧪 Experimentování

Zkus změnit parametry v `CONFIG` a porovnej výsledky:

| Experiment | Parametr | Původní hodnota | Co zkusit |
|---|---|---|---|
| Vypnout reverse | `reverse_input` | `True` | `False` – accuracy dramaticky klesne |
| Větší model | `d_model` | `128` | `256` – přesnější, pomalejší |
| Méně dat | `num_samples` | `80_000` | `20_000` – horší výsledky |
| Více epoch | `epochs` | `30` | `50` – může ještě zlepšit |
| Jiný LR | `lr` | `3e-4` | `1e-3` nebo `1e-4` |
| Víc číslic | `max_digits` | `5` | `7` – těžší úloha |

### Krátká analýza

**Co fungovalo:**
- ✅ Reverse input/output – zásadní trik, bez něj by accuracy výrazně klesla
- ✅ Adam optimizer s LR 3e-4 – standardní volba pro Transformer modely
- ✅ Teacher forcing – urychlilo trénink
- ✅ Gradient clipping na 1.0 – stabilizoval trénink

**Co nefungovalo / co by šlo zlepšit:**
- ❌ Bez reverse: model má problémy s přenosem (carry) u delších čísel
- 💡 Beam search místo greedy decode by mohl dát lepší výsledky u hraničních případů
- 💡 Větší model (`d_model=256`) by mohl zvládnout 6–7 ciferná čísla

**Zvolená Learning Rate:** `3e-4 = 0.0003`  
Tato hodnota je standardní "výchozí" LR pro Adam optimizer u Transformer modelů (z paperu "Attention is All You Need" a praxe). Scheduler pak LR snižoval při stagnaci.

---

## 📚 Reference

- Vaswani et al. (2017): [Attention Is All You Need](https://arxiv.org/abs/1706.03762) – originální Transformer paper
- Sutskever et al. (2014): [Sequence to Sequence Learning](https://arxiv.org/abs/1409.3215) – reverse input trik pro seq2seq
- [PyTorch Transformer dokumentace](https://pytorch.org/docs/stable/nn.html#transformer)

---

*Projekt vytvořen v rámci semestrálního projektu kurzu Large Language Models.*
