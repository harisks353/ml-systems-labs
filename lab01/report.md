# Laboratorium 1: Raport Pomiarów Systemowych ML

## 1. Konfiguracja Środowiska
- **Wersja Pythona**: 3.11.8
- **Zbiór danych**: Breast Cancer Wisconsin Diagnostic (podział 70/30, stratify=True, random_state=42)
- **Zarządzanie zależnościami**: Virtualenv (.venv) z przypiętymi wersjami pakietów (requirements.txt)

## 2. Wyniki Pomiarów

| Model | Dokładność (Accuracy) | Czas treningu (ms) | Opóźnienie inferencji (ms) | Rozmiar modelu (KB) | Delta RSS RAM (MB) |
|---|---|---|---|---|---|
| **Logistic Regression** | 94.15% | 348.69 | 0.0444 | 1.03 | 0.03 |
| **Random Forest** | 93.57% | 134.60 | 2.0332 | 284.07 | 0.25 |

## 3. Analiza Kompromisów (Trade-offs)
- **Dokładność vs Rozmiar i Narzut**:
  - Model *Logistic Regression* osiągnął minimalnie wyższą dokładność (94.15% vs 93.57%), zajmując zaledwie **1.03 KB** pamięci masowej (ponad 275 razy mniej niż Random Forest).
  - *Random Forest* jako zespół 100 drzew decyzyjnych generuje znacznie większy plik binarny (**284.07 KB**).
- **Latencja inferencji**:
  - Regresja logistyczna wykonuje proste mnożenie wektor-macierz, co przekłada się na ultra-niskie opóźnienie pojedynczej predykcji równe **0.0444 ms**.
  - Random Forest wymaga przejścia przez wszystkie drzewa zespołu, co zwiększa czas odpowiedzi do **2.0332 ms** (niemal 46-krotnie dłużej).

## 4. Dopasowanie do Budżetów Wdrożeniowych
- **TinyML / Mikrokontrolery (Cortex-M, <256 KB Flash, <64 KB RAM)**:
  - *Logistic Regression* bez problemu mieści się w limitach pamięciowych (1.03 KB Flash, 0.03 MB RAM).
  - *Random Forest* przekracza typowy budżet Flash mikrokontrolera (284 KB > 256 KB).
- **Mobile / Edge (smartfony, Raspberry Pi)**:
  - Oba modele bez trudu spełniają limity pamięciowe i latencji (<50 ms).
- **Cloud Server**:
  - Oba modele spełniają kryteria SLA z ogromnym zapasem wydajnościowym.
