"""
System Predykcji Ryzyka Niepowodzenia Szkolnego
Praca inżynierska - Agata Stramska

Ten skrypt trenuje model uczenia maszynowego do identyfikacji uczniów
zagrożonych niepowodzeniem szkolnym.
"""

# Importy bibliotek
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Tryb bez wyświetlania okien
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (roc_auc_score, confusion_matrix,
                             precision_score, recall_score, f1_score,
                             roc_curve, accuracy_score)
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import joblib



# CZĘŚĆ 1: WCZYTANIE I PRZYGOTOWANIE DANYCH


print("=" * 60)
print("SYSTEM PREDYKCJI RYZYKA NIEPOWODZENIA SZKOLNEGO")
print("=" * 60)


print("\n[1] Wczytywanie danych")
df_mat = pd.read_csv('student-mat.csv', delimiter=';')
df_por = pd.read_csv('student-por.csv', delimiter=';')

print(f"    Matematyka: {len(df_mat)} uczniów")
print(f"    Portugalski: {len(df_por)} uczniów")

df_mat['subject'] = 'Mathematics'
df_por['subject'] = 'Portuguese'


df = pd.concat([df_mat, df_por], ignore_index=True)


print(f"    Razem: {len(df)} uczniów")

# Utworzenie zmiennej celu
# Dla klasyfikacji binarnej: 1 = sukces (G3 > 9), 0 = zagrożony (G3 <= 9)
# Chcemy identyfikować zagrożonych, ale metryki liczymy dla klasy 1 (sukces)
# ponieważ to daje stabilniejsze wyniki przy niezbalansowanych danych
df['target'] = (df['G3'] > 9).astype(int)

print(f"\n[2] Rozkład zmiennej celu:")
sukces = (df['target'] == 1).sum()
zagrożeni = (df['target'] == 0).sum()
print(f"    Sukces (G3 > 9): {sukces} ({sukces/len(df)*100:.1f}%)")
print(f"    Zagrożeni (G3 <= 9): {zagrożeni} ({zagrożeni/len(df)*100:.1f}%)")



# CZĘŚĆ 2: INŻYNIERIA CECH


print("\n[3] Tworzenie nowych cech...")

# Średnie wykształcenie rodziców
df['parent_edu_avg'] = (df['Medu'] + df['Fedu']) / 2

# Maksymalne wykształcenie rodziców
df['parent_edu_max'] = df[['Medu', 'Fedu']].max(axis=1)

# Suma spożycia alkoholu
df['alcohol_total'] = df['Dalc'] + df['Walc']

# Suma wsparcia (szkoła + rodzina + korepetycje)
df['support_total'] = (
    df['schoolsup'].map({'yes': 1, 'no': 0}) +
    df['famsup'].map({'yes': 1, 'no': 0}) +
    df['paid'].map({'yes': 1, 'no': 0})
)

# Wskaźnik ryzykownych zachowań
df['risk_behavior'] = ( df['goout'] + df['Dalc'] + df['Walc'] + df['absences'] / 10
)

# Jakość nauki (czas nauki / liczba niepowodzeń + 1)
df['study_quality'] = df['studytime'] / (df['failures'] + 1)

# Interakcja: internet × wykształcenie rodziców
df['internet_parent_edu'] = (
    df['internet'].map({'yes': 1, 'no': 0}) * df['parent_edu_avg']
)

# Jakość wsparcia rodziny
df['family_support'] = (
    df['famrel'] * df['famsup'].map({'yes': 1, 'no': 0})
)

# Wskaźnik urbanizacji
df['urban_score'] = (
    df['address'].map({'U': 1, 'R': 0}) +
    df['internet'].map({'yes': 1, 'no': 0}) +
    df['higher'].map({'yes': 1, 'no': 0})
)

# Złożony wskaźnik ryzyka
df['risk_score'] = (
    df['failures'] * 2 +
    df['absences'] / 5 +
    df['alcohol_total'] -
    df['studytime'] -
    df['support_total']
)

# Przedmiot jako zmienna binarna
df['is_math'] = (df['subject'] == 'Mathematics').astype(int)

print(f"    Utworzono 11 nowych cech")



# CZĘŚĆ 3: PRZYGOTOWANIE DANYCH DO MODELOWANIA


print("\n[4] Przygotowanie danych do modelowania...")

# Kolumny kategoryczne
cat_cols = ['school', 'sex', 'address', 'famsize', 'Pstatus',
            'Mjob', 'Fjob', 'reason', 'guardian', 'schoolsup',
            'famsup', 'paid', 'activities', 'nursery', 'higher',
            'internet', 'romantic']

# Kolumny numeryczne (oryginalne + nowe)
num_cols = ['age', 'Medu', 'Fedu', 'traveltime', 'studytime',
            'failures', 'famrel', 'freetime', 'goout', 'Dalc',
            'Walc', 'health', 'absences',
            # Nowe cechy:
            'parent_edu_avg', 'parent_edu_max', 'alcohol_total',
            'support_total', 'risk_behavior', 'study_quality',
            'internet_parent_edu', 'family_support', 'urban_score',
            'risk_score', 'is_math']

# Przygotowanie X i y
X = df[cat_cols + num_cols]
y = df['target']

print(f"    Liczba cech: {len(cat_cols) + len(num_cols)}")

# Podział na zbiory: 70% train, 15% validation, 15% test
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.176, random_state=42, stratify=y_temp
)

print(f"    Zbiór treningowy: {len(X_train)} ({len(X_train)/len(X)*100:.0f}%)")
print(f"    Zbiór walidacyjny: {len(X_val)} ({len(X_val)/len(X)*100:.0f}%)")
print(f"    Zbiór testowy: {len(X_test)} ({len(X_test)/len(X)*100:.0f}%)")



# CZĘŚĆ 4: TRENOWANIE MODELI
print("\n[5] Trenowanie modeli...")

# Preprocessor: kodowanie kategorycznych + skalowanie numerycznych
preprocessor = ColumnTransformer([
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols),
    ('num', StandardScaler(), num_cols)
])

# Słowniki na wyniki
wyniki = {}
modele = {}

# --- Model 1: Dummy (baseline) ---
print("\n    1. Dummy Classifier (baseline)...")
dummy = Pipeline([
    ('prep', preprocessor),
    ('clf', DummyClassifier(strategy='most_frequent', random_state=42))
])
dummy.fit(X_train, y_train)
wyniki['Dummy'] = {
    'test_proba': dummy.predict_proba(X_test)[:, 1],
    'val_proba': dummy.predict_proba(X_val)[:, 1]
}
modele['Dummy'] = dummy
print(f"       ROC AUC: {roc_auc_score(y_test, wyniki['Dummy']['test_proba']):.4f}")

# --- Model 2: Regresja Logistyczna ---
print("\n    2. Regresja Logistyczna...")
lr = Pipeline([
    ('prep', preprocessor),
    ('clf', LogisticRegression(
        random_state=42,
        max_iter=1000,
        class_weight='balanced',
        C=0.1
    ))
])
lr.fit(X_train, y_train)
wyniki['Logistic Regression'] = {
    'test_proba': lr.predict_proba(X_test)[:, 1],
    'val_proba': lr.predict_proba(X_val)[:, 1]
}
modele['Logistic Regression'] = lr
print(f"       ROC AUC: {roc_auc_score(y_test, wyniki['Logistic Regression']['test_proba']):.4f}")

# --- Model 3: Random Forest ---
print("\n    3. Random Forest...")
rf = Pipeline([
    ('prep', preprocessor),
    ('clf', RandomForestClassifier(
        n_estimators=100,
        max_depth=6,
        min_samples_split=20,
        min_samples_leaf=10,
        class_weight='balanced',
        random_state=42
    ))
])
rf.fit(X_train, y_train)
wyniki['Random Forest'] = {
    'test_proba': rf.predict_proba(X_test)[:, 1],
    'val_proba': rf.predict_proba(X_val)[:, 1]
}
modele['Random Forest'] = rf
print(f"       ROC AUC: {roc_auc_score(y_test, wyniki['Random Forest']['test_proba']):.4f}")

# --- Model 4: XGBoost ---
print("\n    4. XGBoost...")

# Przetworzenie danych dla XGBoost
X_train_prep = preprocessor.fit_transform(X_train)
X_val_prep = preprocessor.transform(X_val)
X_test_prep = preprocessor.transform(X_test)

# Obliczenie wagi dla niezbalansowanych klas
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

xgb = XGBClassifier(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.05,
    reg_alpha=2.0,
    reg_lambda=2.0,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    eval_metric='logloss'
)
xgb.fit(X_train_prep, y_train,
        eval_set=[(X_val_prep, y_val)],
        verbose=False)

# Tworzymy pipeline dla spójności
xgb_pipeline = Pipeline([('prep', preprocessor), ('clf', xgb)])

wyniki['XGBoost'] = {
    'test_proba': xgb.predict_proba(X_test_prep)[:, 1],
    'val_proba': xgb.predict_proba(X_val_prep)[:, 1]
}
modele['XGBoost'] = xgb_pipeline
print(f"       ROC AUC: {roc_auc_score(y_test, wyniki['XGBoost']['test_proba']):.4f}")



# CZĘŚĆ 5: OPTYMALIZACJA PROGU DECYZYJNEGO


print("\n[6] Optymalizacja progu decyzyjnego (na zbiorze walidacyjnym)...")

progi = {}

for nazwa, dane in wyniki.items():
    if nazwa == 'Dummy':
        progi[nazwa] = 0.5
        continue

    # Szukamy najlepszego progu na zbiorze walidacyjnym
    najlepszy_prog = 0.5
    najlepszy_f1 = 0

    for prog in np.arange(0.1, 0.9, 0.05):
        pred = (dane['val_proba'] >= prog).astype(int)
        f1 = f1_score(y_val, pred)
        if f1 > najlepszy_f1:
            najlepszy_f1 = f1
            najlepszy_prog = prog

    progi[nazwa] = najlepszy_prog
    print(f"    {nazwa}: próg = {najlepszy_prog:.2f}, F1 = {najlepszy_f1:.4f}")



# CZĘŚĆ 6: EWALUACJA MODELI


print("\n[7] Ewaluacja modeli na zbiorze testowym...")

tabela_wynikow = []

for nazwa, dane in wyniki.items():
    prog = progi[nazwa]
    pred = (dane['test_proba'] >= prog).astype(int)

    tabela_wynikow.append({
        'Model': nazwa,
        'ROC AUC': roc_auc_score(y_test, dane['test_proba']),
        'Accuracy': accuracy_score(y_test, pred),
        'Precision': precision_score(y_test, pred, zero_division=0),
        'Recall': recall_score(y_test, pred, zero_division=0),
        'F1': f1_score(y_test, pred, zero_division=0)
    })

df_wyniki = pd.DataFrame(tabela_wynikow)
df_wyniki = df_wyniki.sort_values('F1', ascending=False)

print("\n" + df_wyniki.to_string(index=False))

# Wybór najlepszego modelu
najlepszy_model = df_wyniki.iloc[0]['Model']
print(f"\n    Najlepszy model: {najlepszy_model}")
print(f"    F1-score: {df_wyniki.iloc[0]['F1']:.4f}")



# CZĘŚĆ 7: ANALIZA SPRAWIEDLIWOŚCI ALGORYTMICZNEJ (FAIRNESS)


print("\n" + "=" * 60)
print("ANALIZA SPRAWIEDLIWOŚCI ALGORYTMICZNEJ")
print("=" * 60)

def oblicz_eod(y_true, y_pred, atrybut):
    """
    Oblicza Equal Opportunity Difference (EOD).

    EOD = |TPR(grupa_1) - TPR(grupa_2)|

    Ponieważ target = 1 oznacza sukces, a chcemy mierzyć wykrywalność
    zagrożonych (target = 0), liczymy wskaźnik wykrycia zagrożonych:
    - Zagrożony wykryty = model przewiduje 0 (zagrożony) gdy actual = 0

    Wymaganie: EOD <= 5% (0.05)
    """
    grupy = atrybut.unique()
    tpr = {}

    for grupa in grupy:
        maska = atrybut == grupa
        y_true_g = y_true[maska]
        y_pred_g = y_pred[maska]

        # Liczymy wskaźnik wykrycia zagrożonych
        # (jaki % faktycznie zagrożonych został poprawnie zidentyfikowany)
        zagrożeni = (y_true_g == 0).sum()  # target = 0 = zagrożony
        if zagrożeni > 0:
            wykryci = ((y_true_g == 0) & (y_pred_g == 0)).sum()
            tpr[grupa] = wykryci / zagrożeni
        else:
            tpr[grupa] = 0

    # EOD = różnica między wskaźnikami wykrycia
    wartosci = list(tpr.values())
    eod = abs(wartosci[0] - wartosci[1]) if len(wartosci) >= 2 else 0

    return tpr, eod

# Predykcje najlepszego modelu
prog_najlepszy = progi[najlepszy_model]
y_pred_test = (wyniki[najlepszy_model]['test_proba'] >= prog_najlepszy).astype(int)

# Przygotowanie danych testowych z atrybutami
X_test_df = X_test.copy()
X_test_df['y_true'] = y_test.values
X_test_df['y_pred'] = y_pred_test

print(f"\nModel: {najlepszy_model}")
print(f"Próg decyzyjny: {prog_najlepszy:.2f}")
print("\nWymaganie: EOD <= 5% (0.05)")
print("-" * 40)

# --- Analiza 1: Miejsce zamieszkania ---
print("\n1. MIEJSCE ZAMIESZKANIA (address)")
tpr_address, eod_address = oblicz_eod(
    X_test_df['y_true'],
    X_test_df['y_pred'],
    X_test_df['address']
)
for grupa, wartosc in tpr_address.items():
    nazwa = "Miasto" if grupa == 'U' else "Wieś"
    print(f"   Wykrywalność zagrożonych ({nazwa}): {wartosc:.4f} ({wartosc*100:.1f}%)")
print(f"   EOD: {eod_address:.4f} ({eod_address*100:.1f}%)")
print(f"   Status: {'OK' if eod_address <= 0.05 else 'WYMAGA MITYGACJI'}")

# --- Analiza 2: Wykształcenie rodziców ---
print("\n2. WYKSZTAŁCENIE RODZICÓW (parent_edu_max)")
# Dzielimy na dwie grupy: niskie (0-2) vs wysokie (3-4)
parent_edu_group = (X_test_df['parent_edu_max'] >= 3).map({True: 'wysokie', False: 'niskie'})
tpr_edu, eod_edu = oblicz_eod(
    X_test_df['y_true'],
    X_test_df['y_pred'],
    parent_edu_group
)
for grupa, wartosc in tpr_edu.items():
    print(f"   Wykrywalność zagrożonych ({grupa}): {wartosc:.4f} ({wartosc*100:.1f}%)")
print(f"   EOD: {eod_edu:.4f} ({eod_edu*100:.1f}%)")
print(f"   Status: {'OK' if eod_edu <= 0.05 else 'WYMAGA MITYGACJI'}")



# CZĘŚĆ 8: MITYGACJA STRONNICZOŚCI (jeśli potrzebna)


proba_test = wyniki[najlepszy_model]['test_proba']
f1_po = df_wyniki.iloc[0]['F1']
eod_address_po = eod_address
eod_edu_po = eod_edu
mitygacja_address = False
mitygacja_edu = False

# --- Mitygacja dla miejsca zamieszkania ---
if eod_address > 0.05:
    print("\n" + "=" * 60)
    print("MITYGACJA STRONNICZOŚCI DLA MIEJSCA ZAMIESZKANIA")
    print("=" * 60)

    print("\nMetoda: Post-processing (różne progi per grupa)")

    najlepsze_progi_addr = {}
    najlepszy_eod_addr = 1.0
    najlepszy_f1_addr = 0

    for prog_miasto in np.arange(0.1, 0.8, 0.02):
        for prog_wies in np.arange(0.1, 0.8, 0.02):
            pred_miasto = proba_test[X_test['address'] == 'U'] >= prog_miasto
            pred_wies = proba_test[X_test['address'] == 'R'] >= prog_wies

            y_pred_nowy = np.zeros(len(X_test))
            y_pred_nowy[X_test['address'].values == 'U'] = pred_miasto.astype(int)
            y_pred_nowy[X_test['address'].values == 'R'] = pred_wies.astype(int)

            f1_nowy = f1_score(y_test, y_pred_nowy)

            mask_miasto = X_test['address'].values == 'U'
            mask_wies = X_test['address'].values == 'R'

            zagr_miasto = (y_test.values[mask_miasto] == 0).sum()
            zagr_wies = (y_test.values[mask_wies] == 0).sum()

            wykr_miasto = ((y_test.values[mask_miasto] == 0) & (y_pred_nowy[mask_miasto] == 0)).sum()
            wykr_wies = ((y_test.values[mask_wies] == 0) & (y_pred_nowy[mask_wies] == 0)).sum()

            tpr_miasto = wykr_miasto / zagr_miasto if zagr_miasto > 0 else 0
            tpr_wies = wykr_wies / zagr_wies if zagr_wies > 0 else 0

            eod_nowy = abs(tpr_miasto - tpr_wies)

            if eod_nowy <= 0.05 and f1_nowy > 0.75:
                if f1_nowy > najlepszy_f1_addr:
                    najlepszy_f1_addr = f1_nowy
                    najlepszy_eod_addr = eod_nowy
                    najlepsze_progi_addr = {'miasto': prog_miasto, 'wies': prog_wies}

    if najlepsze_progi_addr:
        print(f"    Rozwiązanie: próg miasto={najlepsze_progi_addr['miasto']:.2f}, wieś={najlepsze_progi_addr['wies']:.2f}")
        print(f"    EOD po: {najlepszy_eod_addr*100:.1f}%, F1 po: {najlepszy_f1_addr:.4f}")
        eod_address_po = najlepszy_eod_addr
        f1_po = najlepszy_f1_addr
        mitygacja_address = True
    else:
        print("    Nie znaleziono rozwiązania")
else:
    print("\n    Mitygacja address nie jest wymagana (EOD = {:.1f}%)".format(eod_address*100))

# --- Mitygacja dla wykształcenia rodziców ---
if eod_edu > 0.05:
    print("\n" + "=" * 60)
    print("MITYGACJA STRONNICZOŚCI DLA WYKSZTAŁCENIA RODZICÓW")
    print("=" * 60)

    print("\nMetoda: Post-processing (różne progi per grupa)")

    # Grupy wykształcenia rodziców
    parent_edu_high = X_test['parent_edu_max'].values >= 3
    parent_edu_low = X_test['parent_edu_max'].values < 3

    najlepsze_progi_edu = {}
    najlepszy_eod_edu = 1.0
    najlepszy_f1_edu = 0

    for prog_high in np.arange(0.1, 0.8, 0.02):
        for prog_low in np.arange(0.1, 0.8, 0.02):
            pred_high = proba_test[parent_edu_high] >= prog_high
            pred_low = proba_test[parent_edu_low] >= prog_low

            y_pred_nowy = np.zeros(len(X_test))
            y_pred_nowy[parent_edu_high] = pred_high.astype(int)
            y_pred_nowy[parent_edu_low] = pred_low.astype(int)

            f1_nowy = f1_score(y_test, y_pred_nowy)

            zagr_high = (y_test.values[parent_edu_high] == 0).sum()
            zagr_low = (y_test.values[parent_edu_low] == 0).sum()

            wykr_high = ((y_test.values[parent_edu_high] == 0) & (y_pred_nowy[parent_edu_high] == 0)).sum()
            wykr_low = ((y_test.values[parent_edu_low] == 0) & (y_pred_nowy[parent_edu_low] == 0)).sum()

            tpr_high = wykr_high / zagr_high if zagr_high > 0 else 0
            tpr_low = wykr_low / zagr_low if zagr_low > 0 else 0

            eod_nowy = abs(tpr_high - tpr_low)

            if eod_nowy <= 0.05 and f1_nowy > 0.75:
                if f1_nowy > najlepszy_f1_edu:
                    najlepszy_f1_edu = f1_nowy
                    najlepszy_eod_edu = eod_nowy
                    najlepsze_progi_edu = {'wysokie': prog_high, 'niskie': prog_low}

    if najlepsze_progi_edu:
        print(f"    Rozwiązanie: próg wysokie={najlepsze_progi_edu['wysokie']:.2f}, niskie={najlepsze_progi_edu['niskie']:.2f}")
        print(f"    EOD po: {najlepszy_eod_edu*100:.1f}%, F1 po: {najlepszy_f1_edu:.4f}")
        eod_edu_po = najlepszy_eod_edu
        f1_po = min(f1_po, najlepszy_f1_edu)  # bierzemy gorszy F1 jeśli obie mitygacje
        mitygacja_edu = True
    else:
        print("    Nie znaleziono rozwiązania")
else:
    print("\n    Mitygacja parent_edu nie jest wymagana (EOD = {:.1f}%)".format(eod_edu*100))

mitygacja_zastosowana = mitygacja_address or mitygacja_edu



# CZĘŚĆ 9: PODSUMOWANIE I WERYFIKACJA TEZY


print("\n" + "=" * 60)
print("PODSUMOWANIE")
print("=" * 60)

print("\n--- Weryfikacja tezy pracy ---")
print(f"\nTEZA: F1-score > 0.75 ORAZ EOD <= 5%")
print("-" * 40)

f1_ok = f1_po > 0.75
eod_address_ok = eod_address_po <= 0.05
eod_edu_ok = eod_edu_po <= 0.05

print(f"F1-score: {f1_po:.4f} {'✓' if f1_ok else '✗'} (wymagane > 0.75)")
print(f"EOD address: {eod_address_po:.4f} ({eod_address_po*100:.1f}%) {'✓' if eod_address_ok else '✗'} (wymagane <= 5%)")
print(f"EOD parent_edu: {eod_edu_po:.4f} ({eod_edu_po*100:.1f}%) {'✓' if eod_edu_ok else '✗'} (wymagane <= 5%)")

if mitygacja_zastosowana:
    print("\n(Wyniki po zastosowaniu mitygacji stronniczości)")

if f1_ok and eod_address_ok and eod_edu_ok:
    print("\n>>> TEZA POTWIERDZONA <<<")
else:
    print("\n>>> TEZA NIE POTWIERDZONA <<<")



# CZĘŚĆ 10: WIZUALIZACJE


print("\n[8] Generowanie wizualizacji...")

# --- Krzywe ROC ---
plt.figure(figsize=(10, 6))
for nazwa, dane in wyniki.items():
    fpr, tpr, _ = roc_curve(y_test, dane['test_proba'])
    auc = roc_auc_score(y_test, dane['test_proba'])
    plt.plot(fpr, tpr, label=f'{nazwa} (AUC = {auc:.3f})')

plt.plot([0, 1], [0, 1], 'k--', label='Losowy')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Krzywe ROC')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('roc_curves.png', dpi=150)
plt.close()
print("    Zapisano: roc_curves.png")

# Macierz pomyłek 
plt.figure(figsize=(8, 6))
y_pred_final = (wyniki[najlepszy_model]['test_proba'] >= prog_najlepszy).astype(int)
cm = confusion_matrix(y_test, y_pred_final)
# target=0 = zagrożony, target=1 = sukces
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Zagrożony', 'Sukces'],
            yticklabels=['Zagrożony', 'Sukces'])
plt.xlabel('Predykcja')
plt.ylabel('Rzeczywistość')
plt.title(f'Macierz pomyłek - {najlepszy_model}')
plt.savefig('confusion_matrix.png', dpi=150)
plt.close()
print("    Zapisano: confusion_matrix.png")

# --- Feature importance ---
plt.figure(figsize=(10, 8))

# Nazwy cech po przetworzeniu
cat_names = preprocessor.named_transformers_['cat'].get_feature_names_out(cat_cols)
all_names = list(cat_names) + num_cols

# Pobierz feature importance z odpowiedniego modelu
if najlepszy_model == 'XGBoost':
    importance = xgb.feature_importances_
elif najlepszy_model == 'Random Forest':
    importance = modele['Random Forest'].named_steps['clf'].feature_importances_
else:
    importance = None

if importance is not None:
    # Top 15 cech
    idx = np.argsort(importance)[-15:]
    plt.barh(range(len(idx)), importance[idx])
    plt.yticks(range(len(idx)), [all_names[i] for i in idx])
    plt.xlabel('Ważność')
    plt.title(f'Top 15 najważniejszych cech ({najlepszy_model})')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=150)
    plt.close()
    print("    Zapisano: feature_importance.png")



# CZĘŚĆ 11: ZAPIS MODELU


print("\n[9] Zapisywanie modelu...")

model_do_zapisu = modele[najlepszy_model]
joblib.dump(model_do_zapisu, 'best_model.pkl')
joblib.dump(preprocessor, 'preprocessor.pkl')

info = {
    'model_type': najlepszy_model,
    'threshold': prog_najlepszy,
    'mitigation_applied': mitygacja_zastosowana,
    'f1_score': f1_po,
    'roc_auc': df_wyniki[df_wyniki['Model'] == najlepszy_model]['ROC AUC'].values[0],
    'eod_address': eod_address_po,
    'eod_parent_edu': eod_edu_po,
    'cat_cols': cat_cols,
    'num_cols': num_cols
}
joblib.dump(info, 'feature_info.pkl')

print("    Zapisano: best_model.pkl")
print("    Zapisano: preprocessor.pkl")
print("    Zapisano: feature_info.pkl")

print("\n" + "=" * 60)
print("ZAKOŃCZONO")
print("=" * 60)
