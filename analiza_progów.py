"""
Skrypt do analizy rzeczywistych progów ryzyka
Oblicza rozkład predykcji modelu i sugeruje optymalne progi
"""

import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("ANALIZA PROGÓW RYZYKA - DIAGNOSTYKA MODELU")
print("=" * 70)

try:
    # Wczytaj model i dane o cechach
    print("\n[1] Wczytywanie modelu...")
    model = joblib.load('best_model.pkl')
    feature_info = joblib.load('feature_info.pkl')

    cat_cols = feature_info.get('cat_cols', [])
    num_cols = feature_info.get('num_cols', [])

    print(f"    ✓ Model załadowany")
    print(f"    ✓ Cechy kategoryczne: {len(cat_cols)}")
    print(f"    ✓ Cechy numeryczne: {len(num_cols)}")

    # Wczytaj dane
    print("\n[2] Wczytywanie danych...")
    df_mat = pd.read_csv('student-mat.csv', delimiter=';')
    df_por = pd.read_csv('student-por.csv', delimiter=';')

    df_mat['subject'] = 'Mathematics'
    df_por['subject'] = 'Portuguese'
    df = pd.concat([df_mat, df_por], ignore_index=True)

    # Zmienne docelowe
    df['target'] = (df['G3'] > 9).astype(int)
    df['is_at_risk'] = (df['G3'] <= 9).astype(int)

    print(f"    ✓ Razem uczniów: {len(df)}")
    print(f"    ✓ Zagrożeni (G3 ≤ 9): {df['is_at_risk'].sum()} ({df['is_at_risk'].mean()*100:.1f}%)")
    print(f"    ✓ Bezpieczni (G3 > 9): {(1-df['is_at_risk']).sum()} ({(1-df['is_at_risk']).mean()*100:.1f}%)")

    # Oblicz predykcje
    print("\n[3] Obliczanie predykcji modelu...")
    X = df[cat_cols + num_cols]
    y_pred_proba = model.predict_proba(X)[:, 1]

    print(f"    ✓ Predykcje obliczone")

    # Statystyki
    print("\n" + "=" * 70)
    print("STATYSTYKI PREDYKCJI MODELU")
    print("=" * 70)

    print(f"\nMIN ryzyko:           {y_pred_proba.min()*100:6.2f}%")
    print(f"MAX ryzyko:           {y_pred_proba.max()*100:6.2f}%")
    print(f"ŚREDNIA:              {y_pred_proba.mean()*100:6.2f}%")
    print(f"MEDIANA:              {np.median(y_pred_proba)*100:6.2f}%")
    print(f"STD DEV:              {y_pred_proba.std()*100:6.2f}%")

    # Percentyle
    print("\n" + "-" * 70)
    print("PERCENTYLE ROZKŁADU PREDYKCJI:")
    print("-" * 70)
    percentiles = [5, 10, 20, 25, 33, 50, 66, 75, 80, 90, 95]
    for p in percentiles:
        val = np.percentile(y_pred_proba, p)
        print(f"  {p:2d}%: {val*100:6.2f}%")

    # Rozkład uczniów
    print("\n" + "-" * 70)
    print("ROZKŁAD UCZNIÓW PO RYZYKU:")
    print("-" * 70)

    bins = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    labels = ['0-10%', '10-20%', '20-30%', '30-40%', '40-50%', '50-60%', '60-70%', '70-80%', '80-90%', '90-100%']

    for i in range(len(bins)-1):
        mask = (y_pred_proba >= bins[i]) & (y_pred_proba < bins[i+1])
        count = mask.sum()
        pct = count / len(y_pred_proba) * 100
        bar = '█' * int(pct)
        print(f"  {labels[i]:8s}: {count:4d} ({pct:5.1f}%) {bar}")

    # Porównanie predykcji z rzeczywistością
    print("\n" + "=" * 70)
    print("PORÓWNANIE PREDYKCJI Z RZECZYWISTOŚCIĄ")
    print("=" * 70)

    zagrożeni = df['is_at_risk'] == 1
    bezpieczni = df['is_at_risk'] == 0

    print(f"\nDla ZAGROŻONYCH uczniów (G3 ≤ 9):")
    print(f"  Min predykcja:      {y_pred_proba[zagrożeni].min()*100:6.2f}%")
    print(f"  Średnia predykcja:  {y_pred_proba[zagrożeni].mean()*100:6.2f}%")
    print(f"  Mediana predykcja:  {np.median(y_pred_proba[zagrożeni])*100:6.2f}%")
    print(f"  Max predykcja:      {y_pred_proba[zagrożeni].max()*100:6.2f}%")

    print(f"\nDla BEZPIECZNYCH uczniów (G3 > 9):")
    print(f"  Min predykcja:      {y_pred_proba[bezpieczni].min()*100:6.2f}%")
    print(f"  Średnia predykcja:  {y_pred_proba[bezpieczni].mean()*100:6.2f}%")
    print(f"  Mediana predykcja:  {np.median(y_pred_proba[bezpieczni])*100:6.2f}%")
    print(f"  Max predykcja:      {y_pred_proba[bezpieczni].max()*100:6.2f}%")

    # REKOMENDACJE PROGÓW
    print("\n" + "=" * 70)
    print("REKOMENDOWANE PROGI")
    print("=" * 70)

    # Oblicz naturalne cięcia
    p33 = np.percentile(y_pred_proba, 33)
    p50 = np.percentile(y_pred_proba, 50)
    p66 = np.percentile(y_pred_proba, 66)

    p25 = np.percentile(y_pred_proba, 25)
    p75 = np.percentile(y_pred_proba, 75)

    print("\n📊 OPCJA 1: KWARTYLOWA (NAJBARDZIEJ NATURALNA)")
    print("-" * 70)
    print(f"  🟢 NISKIE RYZYKO:    0.00% - {p25*100:5.1f}%")
    print(f"  🟡 ŚREDNIE RYZYKO:   {p25*100:5.1f}% - {p75*100:5.1f}%")
    print(f"  🔴 WYSOKIE RYZYKO:   {p75*100:5.1f}% - 100.00%")

    # Liczba uczniów w każdej kategorii
    low = (y_pred_proba < p25).sum()
    mid = ((y_pred_proba >= p25) & (y_pred_proba < p75)).sum()
    high = (y_pred_proba >= p75).sum()

    print(f"\n  Rozkład uczniów:")
    print(f"    Niskie:  {low} ({low/len(df)*100:.1f}%)")
    print(f"    Średnie: {mid} ({mid/len(df)*100:.1f}%)")
    print(f"    Wysokie: {high} ({high/len(df)*100:.1f}%)")

    print("\n📊 OPCJA 2: TERCIOWA (3 RÓWNE CZĘŚCI)")
    print("-" * 70)
    print(f"  🟢 NISKIE RYZYKO:    0.00% - {p33*100:5.1f}%")
    print(f"  🟡 ŚREDNIE RYZYKO:   {p33*100:5.1f}% - {p66*100:5.1f}%")
    print(f"  🔴 WYSOKIE RYZYKO:   {p66*100:5.1f}% - 100.00%")

    low2 = (y_pred_proba < p33).sum()
    mid2 = ((y_pred_proba >= p33) & (y_pred_proba < p66)).sum()
    high2 = (y_pred_proba >= p66).sum()

    print(f"\n  Rozkład uczniów:")
    print(f"    Niskie:  {low2} ({low2/len(df)*100:.1f}%)")
    print(f"    Średnie: {mid2} ({mid2/len(df)*100:.1f}%)")
    print(f"    Wysokie: {high2} ({high2/len(df)*100:.1f}%)")

    print("\n📊 OPCJA 3: OPARTA NA RZECZYWISTOŚCI (REKOMENDOWANA)")
    print("-" * 70)
    p20 = np.percentile(y_pred_proba, 20)
    p80 = np.percentile(y_pred_proba, 80)
    print(f"  🟢 NISKIE RYZYKO:    0.00% - {p20*100:5.1f}%")
    print(f"  🟡 ŚREDNIE RYZYKO:   {p20*100:5.1f}% - {p80*100:5.1f}%")
    print(f"  🔴 WYSOKIE RYZYKO:   {p80*100:5.1f}% - 100.00%")

    low3 = (y_pred_proba < p20).sum()
    mid3 = ((y_pred_proba >= p20) & (y_pred_proba < p80)).sum()
    high3 = (y_pred_proba >= p80).sum()

    print(f"\n  Rozkład uczniów:")
    print(f"    Niskie:  {low3} ({low3/len(df)*100:.1f}%)")
    print(f"    Średnie: {mid3} ({mid3/len(df)*100:.1f}%)")
    print(f"    Wysokie: {high3} ({high3/len(df)*100:.1f}%)")

    # Rekomendacja
    print("\n" + "=" * 70)
    print("🎯 MOJA REKOMENDACJA")
    print("=" * 70)
    print(f"\nUżyj OPCJI 1 (KWARTYLOWĄ) bo:")
    print(f"  ✓ Dzieli uczniów równomiernie")
    print(f"  ✓ Oparta na rzeczywistym rozkładzie modelu")
    print(f"  ✓ Progi: {p25*100:.1f}% i {p75*100:.1f}%")
    print(f"  ✓ Jest naturalna dla tego rozkładu")

    print("\n" + "=" * 70)
    print("INSTRUKCJA: zmień te linie w app.py:")
    print("=" * 70)
    print(f"""
            if risk_probability > {p75:.2f}:
                color = "#dc3545"
                label = "WYSOKIE RYZYKO"
                opis_ryzyka = "Uczeń wymaga natychmiastowego wsparcia"
            elif risk_probability > {p25:.2f}:
                color = "#b8860b"
                label = "ŚREDNIE RYZYKO"
                opis_ryzyka = "Zalecane dodatkowe wsparcie"
            else:
                color = "#228b22"
                label = "NISKIE RYZYKO"
                opis_ryzyka = "Uczeń prawdopodobnie poradzi sobie dobrze"
    """)

    print("\n✅ Koniec analizy!")

except FileNotFoundError as e:
    print(f"\n❌ BŁĄD: Nie znaleziono pliku {e}")
    print("Upewnij się, że jesteś w katalogu z modelami i danymi")
except Exception as e:
    print(f"\n❌ BŁĄD: {e}")
    import traceback
    traceback.print_exc()
