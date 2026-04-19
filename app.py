import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go


st.set_page_config(
    page_title="Predykcja Nierówności Edukacyjnych",
    layout="wide"
)


st.title("System Predykcji Ryzyka Niepowodzenia Szkolnego")


@st.cache_resource
def load_model():
    """Laduje model predykcyjny"""
    try:
        model_info = {
            'model': joblib.load('best_model.pkl'),
            'feature_info': joblib.load('feature_info.pkl'),
            'name': 'Random Forest (matematyka + portugalski)'
        }
        return model_info
    except FileNotFoundError:
        st.error("Model nie znaleziony. Uruchom najpierw: python modele.py")
        return None

@st.cache_data
def load_data():
    """Laduje dane treningowe"""
    try:
        df_mat = pd.read_csv('student-mat.csv', delimiter=';')
        df_por = pd.read_csv('student-por.csv', delimiter=';')
        df_mat['subject'] = 'Mathematics'
        df_por['subject'] = 'Portuguese'
        df = pd.concat([df_mat, df_por], axis=0, ignore_index=True)
        return df
    except FileNotFoundError:
        st.error("Nie znaleziono plikow danych.")
        return None


df = load_data()
model_info = load_model()


st.markdown("---")
st.subheader("O systemie")
st.write("""
Ta aplikacja wykorzystuje uczenie maszynowe do identyfikacji uczniów zagrożonych niepowodzeniem szkolnym.
Model został wytrenowany na danych z 1044 uczniów portugalskich szkół średnich (matematyka i język portugalski).
""")

st.subheader("Zastosowanie")
st.write("""
- Wczesna identyfikacja uczniów wymagających dodatkowej pomocy
- Analiza czynników wpływających na wyniki edukacyjne
- Wsparcie decyzji pedagogicznych
""")

st.subheader("Jak działa")
st.write("""
- Model analizuje dane demograficzne, społeczne i edukacyjne ucznia
- Zwraca prawdopodobieństwo niepowodzenia (ocena końcowa <= 9 punktów na skali 0-20)
- Algorytm: Random Forest z analizą sprawiedliwości algorytmicznej (fairness)
""")

st.subheader("Wyniki modelu")
st.write("""
- F1-score: 0.89 (wymagane > 0.75)
- EOD address: 2.0% (wymagane <= 5%)
- EOD parent_edu: 1.9% (wymagane <= 5%)
""")

if model_info:
    st.success("Model zaladowany pomyslnie.")


st.markdown("---")
st.header("Eksploracja Danych")
st.write("Podstawowa analiza danych używanych do trenowania modelu. Dane pochodzą z dwóch przedmiotów: matematyki (395 uczniów) i języka portugalskiego (649 uczniów).")

if df is not None:
    
    st.sidebar.title("Filtry")
    school_filter = st.sidebar.multiselect(
        "Szkoła:",
        options=df['school'].unique(),
        default=df['school'].unique()
    )
    sex_filter = st.sidebar.multiselect(
        "Płeć:",
        options=df['sex'].unique(),
        default=df['sex'].unique()
    )
    subject_filter = st.sidebar.multiselect(
        "Przedmiot:",
        options=df['subject'].unique(),
        default=df['subject'].unique()
    )

    
    df_filtered = df[
        (df['school'].isin(school_filter)) &
        (df['sex'].isin(sex_filter)) &
        (df['subject'].isin(subject_filter))
    ]

    # Metryki
    st.subheader("Statystyki")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Liczba uczniów", len(df_filtered))
    with col2:
        avg_grade = df_filtered['G3'].mean()
        st.metric("Średnia ocena końcowa", f"{avg_grade:.2f}")
    with col3:
        at_risk_pct = (df_filtered['G3'] <= 9).mean() * 100
        st.metric("% zagrożonych (G3≤9)", f"{at_risk_pct:.1f}%")
    with col4:
        avg_absences = df_filtered['absences'].mean()
        st.metric("Średnia absencji", f"{avg_absences:.1f}")

    st.markdown("---")

    # Wizualizacje - 2 ZAKŁADKI
    tab1, tab2 = st.tabs(["Rozkład ocen", "Korelacje"])

    with tab1:
        st.subheader("Rozkład ocen końcowych")
        st.write("Histogram pokazuje rozkład ocen. Czerwona linia (próg=10) rozdziela uczniów zagrożonych (G3≤9) od niezagrożonych.")

        fig = px.histogram(
            df_filtered, x='G3', nbins=20,
            title='Histogram ocen końcowych',
            labels={'G3': 'Ocena końcowa (0-20)', 'count': 'Liczba'},
            color_discrete_sequence=['#1f77b4']
        )
        fig.add_vline(x=10, line_dash="dash", line_color="red", annotation_text="Próg ryzyka")
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.subheader("Korelacje z oceną końcową")
        st.write("Korelacja Pearsona między zmiennymi numerycznymi a oceną końcową.")

        num_cols = ['age', 'Medu', 'Fedu', 'traveltime', 'studytime', 'failures',
                   'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health', 'absences', 'G3']

        corr_matrix = df_filtered[num_cols].corr()
        corr_with_g3 = corr_matrix['G3'].drop('G3').sort_values(ascending=False).head(10)

        fig = px.bar(
            x=corr_with_g3.values, y=corr_with_g3.index, orientation='h',
            title='Top 10 korelacji z oceną końcową',
            labels={'x': 'Współczynnik korelacji', 'y': 'Zmienna'},
            color=corr_with_g3.values, color_continuous_scale='RdBu_r'
        )
        st.plotly_chart(fig, use_container_width=True)


# SEKCJA 2: INFORMACJE O MODELU

st.markdown("---")
st.header("Informacje o modelu")

if model_info:
    info = model_info['feature_info']

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Algorytm", info.get('model_type', 'Random Forest'))
    with col2:
        st.metric("ROC AUC", f"{info.get('roc_auc', 0):.4f}")
    with col3:
        st.metric("F1-score", f"{info.get('f1_score', 0):.4f}")
    with col4:
        mitigation = "Tak" if info.get('mitigation_applied', False) else "Nie"
        st.metric("Mitygacja", mitigation)

    st.markdown("---")
    st.subheader("Sprawiedliwosc algorytmiczna (Fairness)")

    col1, col2 = st.columns(2)
    with col1:
        eod_addr = info.get('eod_address', 0) * 100
        status_addr = "OK" if eod_addr <= 5 else "WYMAGA UWAGI"
        st.metric("EOD - Miejsce zamieszkania", f"{eod_addr:.1f}%", delta=status_addr, delta_color="off")
    with col2:
        eod_edu = info.get('eod_parent_edu', 0) * 100
        status_edu = "OK" if eod_edu <= 5 else "WYMAGA UWAGI"
        st.metric("EOD - Wyksztalcenie rodzicow", f"{eod_edu:.1f}%", delta=status_edu, delta_color="off")

    st.info("Equal Opportunity Difference (EOD) mierzy roznice w wykrywalnosci uczniow zagrożonych miedzy grupami (np. miasto vs wies). Wartosc <= 5% jest uznawana za akceptowalna.")

else:
    st.warning("Model nie zostal zaladowany. Uruchom: python modele.py")


# SEKCJA 3: PREDYKTOR

st.markdown("---")
st.header("Predyktor Ryzyka")
st.subheader("Instrukcja")
st.write("Wypełnij formularz danymi ucznia aby przewidzieć ryzyko niepowodzenia szkolnego.")
st.subheader("Interpretacja wyniku")
st.write("""
- Niskie ryzyko - uczeń prawdopodobnie poradzi sobie dobrze
- Średnie ryzyko - zalecane dodatkowe wsparcie
- Wysokie ryzyko - uczeń wymaga natychmiastowego wsparcia
""")

if model_info is not None:
    with st.form("prediction_form"):
        st.subheader("Dane ucznia")

        # Przedmiot
        subject = st.selectbox(
            "Przedmiot:",
            ['Mathematics', 'Portuguese'],
            help="Wybierz przedmiot, dla którego chcesz przewidzieć ryzyko"
        )

        col1, col2, col3 = st.columns(3)

        # Kolumna 1: Demografia
        with col1:
            st.write("**Dane demograficzne**")
            school = st.selectbox("Szkoła:", ['GP', 'MS'])
            sex = st.selectbox("Płeć:", ['F', 'M'], format_func=lambda x: 'Kobieta' if x=='F' else 'Mężczyzna')
            age = st.slider("Wiek:", 15, 22, 17)
            address = st.selectbox("Miejsce zamieszkania:", ['U', 'R'],
                                  format_func=lambda x: 'Miasto' if x=='U' else 'Wieś')
            famsize = st.selectbox("Wielkość rodziny:", ['LE3', 'GT3'],
                                  format_func=lambda x: '≤3' if x=='LE3' else '>3')
            Pstatus = st.selectbox("Status rodziców:", ['T', 'A'],
                                  format_func=lambda x: 'Razem' if x=='T' else 'Osobno')

        # Kolumna 2: Edukacja rodziców
        with col2:
            st.write("**Edukacja rodziców**")
            Medu = st.select_slider("Wykształcenie matki:", options=[0, 1, 2, 3, 4], value=2,
                                   format_func=lambda x: ['Brak', 'Podstawowe', '5-9 kl', 'Średnie', 'Wyższe'][x])
            Fedu = st.select_slider("Wykształcenie ojca:", options=[0, 1, 2, 3, 4], value=2,
                                   format_func=lambda x: ['Brak', 'Podstawowe', '5-9 kl', 'Średnie', 'Wyższe'][x])
            Mjob = st.selectbox("Praca matki:", ['teacher', 'health', 'services', 'at_home', 'other'],
                               format_func=lambda x: {'teacher': 'Nauczyciel', 'health': 'Zdrowie',
                                                      'services': 'Usługi', 'at_home': 'Dom', 'other': 'Inne'}[x])
            Fjob = st.selectbox("Praca ojca:", ['teacher', 'health', 'services', 'at_home', 'other'],
                               format_func=lambda x: {'teacher': 'Nauczyciel', 'health': 'Zdrowie',
                                                      'services': 'Usługi', 'at_home': 'Dom', 'other': 'Inne'}[x])
            guardian = st.selectbox("Opiekun:", ['mother', 'father', 'other'],
                                   format_func=lambda x: {'mother': 'Matka', 'father': 'Ojciec', 'other': 'Inny'}[x])

        # Kolumna 3: Wsparcie
        with col3:
            st.write("**Wsparcie**")
            schoolsup = st.selectbox("Wsparcie szkoły:", ['no', 'yes'],
                                    format_func=lambda x: 'Tak' if x=='yes' else 'Nie')
            famsup = st.selectbox("Wsparcie rodziny:", ['no', 'yes'],
                                 format_func=lambda x: 'Tak' if x=='yes' else 'Nie')
            paid = st.selectbox("Korepetycje:", ['no', 'yes'],
                               format_func=lambda x: 'Tak' if x=='yes' else 'Nie')
            activities = st.selectbox("Zajęcia pozalekcyjne:", ['no', 'yes'],
                                     format_func=lambda x: 'Tak' if x=='yes' else 'Nie')
            nursery = st.selectbox("Przedszkole:", ['no', 'yes'],
                                  format_func=lambda x: 'Tak' if x=='yes' else 'Nie')
            higher = st.selectbox("Chce studiować:", ['no', 'yes'],
                                 format_func=lambda x: 'Tak' if x=='yes' else 'Nie')
            internet = st.selectbox("Internet:", ['no', 'yes'],
                                   format_func=lambda x: 'Tak' if x=='yes' else 'Nie')

        col1, col2 = st.columns(2)

        # Nauka
        with col1:
            st.write("**Nauka**")
            traveltime = st.slider("Czas dojazdu (1-4):", 1, 4, 2,
                                  help="1:<15min, 2:15-30min, 3:30-60min, 4:>60min")
            studytime = st.slider("Czas nauki (1-4):", 1, 4, 2,
                                 help="1:<2h, 2:2-5h, 3:5-10h, 4:>10h")
            failures = st.slider("Powtórzone klasy:", 0, 3, 0)
            absences = st.slider("Absencje:", 0, 93, 0)
            reason = st.selectbox("Powód wyboru szkoły:", ['home', 'reputation', 'course', 'other'],
                                 format_func=lambda x: {'home': 'Blisko', 'reputation': 'Renoma',
                                                        'course': 'Program', 'other': 'Inne'}[x])

        # Zachowanie
        with col2:
            st.write("**Zachowanie**")
            romantic = st.selectbox("Związek:", ['no', 'yes'],
                                   format_func=lambda x: 'Tak' if x=='yes' else 'Nie')
            famrel = st.slider("Relacje rodzinne (1-5):", 1, 5, 4)
            freetime = st.slider("Wolny czas (1-5):", 1, 5, 3)
            goout = st.slider("Wychodzenie (1-5):", 1, 5, 3)
            Dalc = st.slider("Alkohol w tygodniu (1-5):", 1, 5, 1)
            Walc = st.slider("Alkohol w weekend (1-5):", 1, 5, 1)
            health = st.slider("Stan zdrowia (1-5):", 1, 5, 3)

        submitted = st.form_submit_button("Przewiduj ryzyko", type="primary", use_container_width=True)

    if submitted:
        # dane
        input_data = pd.DataFrame([{
            'school': school, 'sex': sex, 'age': age, 'address': address,
            'famsize': famsize, 'Pstatus': Pstatus, 'Medu': Medu, 'Fedu': Fedu,
            'Mjob': Mjob, 'Fjob': Fjob, 'reason': reason, 'guardian': guardian,
            'traveltime': traveltime, 'studytime': studytime, 'failures': failures,
            'schoolsup': schoolsup, 'famsup': famsup, 'paid': paid,
            'activities': activities, 'nursery': nursery, 'higher': higher,
            'internet': internet, 'romantic': romantic, 'famrel': famrel,
            'freetime': freetime, 'goout': goout, 'Dalc': Dalc, 'Walc': Walc,
            'health': health, 'absences': absences, 'subject': subject
        }])

        # Feature engineering (zgodne z modele.py)
        input_data['parent_edu_avg'] = (input_data['Medu'] + input_data['Fedu']) / 2
        input_data['parent_edu_max'] = input_data[['Medu', 'Fedu']].max(axis=1)
        input_data['alcohol_total'] = input_data['Dalc'] + input_data['Walc']
        input_data['support_total'] = (input_data['schoolsup'].map({'yes': 1, 'no': 0}) +
                                       input_data['famsup'].map({'yes': 1, 'no': 0}) +
                                       input_data['paid'].map({'yes': 1, 'no': 0}))
        input_data['risk_behavior'] = input_data['goout'] + input_data['Dalc'] + input_data['Walc'] + (input_data['absences'] / 10)
        input_data['study_quality'] = input_data['studytime'] / (input_data['failures'] + 1)
        input_data['internet_parent_edu'] = input_data['internet'].map({'yes': 1, 'no': 0}) * input_data['parent_edu_avg']
        input_data['family_support'] = input_data['famrel'] * input_data['famsup'].map({'yes': 1, 'no': 0})
        input_data['urban_score'] = (input_data['address'].map({'U': 1, 'R': 0}) +
                                     input_data['internet'].map({'yes': 1, 'no': 0}) +
                                     input_data['higher'].map({'yes': 1, 'no': 0}))
        input_data['risk_score'] = (input_data['failures'] * 2 +
                                    input_data['absences'] / 5 +
                                    input_data['alcohol_total'] -
                                    input_data['studytime'] -
                                    input_data['support_total'])
        input_data['is_math'] = (input_data['subject'] == 'Mathematics').astype(int)

        # Pobierz model
        selected_model = model_info['model']
        selected_model_info = model_info['feature_info']

        # Predykcja
        try:
            prediction_proba = selected_model.predict_proba(input_data)[0]
            risk_probability = prediction_proba[0]
            risk_percent = int(risk_probability * 100)

            st.markdown("---")

            # === GŁÓWNY WYNIK ===
            if risk_probability > 0.70:
                label = "WYSOKIE RYZYKO"
                opis_ryzyka = "Uczeń wymaga natychmiastowego wsparcia"
                st.error(f"**{label}**\n\n{opis_ryzyka}")
            elif risk_probability > 0.55:
                label = "ŚREDNIE RYZYKO"
                opis_ryzyka = "Zalecane dodatkowe wsparcie"
                st.warning(f"**{label}**\n\n{opis_ryzyka}")
            else:
                label = "NISKIE RYZYKO"
                opis_ryzyka = "Uczeń prawdopodobnie poradzi sobie dobrze"
                st.success(f"**{label}**\n\n{opis_ryzyka}")

            #  PROFIL UCZNIA -PODSUMOWANIE
            st.subheader("Profil ucznia")

            col1, col2, col3, col4 = st.columns(4)

            with col1:
                plec_label = "Kobieta" if sex == 'F' else "Mężczyzna"
                st.metric("Wiek / Płeć", f"{age} lat, {plec_label}")
            with col2:
                miejsce = "Miasto" if address == 'U' else "Wieś"
                st.metric("Miejsce zamieszkania", miejsce)
            with col3:
                przedmiot = "Matematyka" if subject == 'Mathematics' else "Portugalski"
                st.metric("Przedmiot", przedmiot)
            with col4:
                edu_labels = ['Brak', 'Podst.', '5-9 kl', 'Średnie', 'Wyższe']
                st.metric("Wykszt. rodziców", f"{edu_labels[Medu]} / {edu_labels[Fedu]}")

            st.markdown("---")

            #  ANALIZA CZYNNIKÓW 
            st.subheader("Analiza czynników")

            # Zbieranie czynników ryzyka i ochronnych
            czynniki_ryzyka = []
            czynniki_ochronne = []

            # Nieobecności
            if absences > 20:
                czynniki_ryzyka.append(("Nieobecności", f"{absences} (bardzo wysoko)", 3))
            elif absences > 10:
                czynniki_ryzyka.append(("Nieobecności", f"{absences} (podwyższone)", 2))
            elif absences <= 3:
                czynniki_ochronne.append(("Frekwencja", f"Tylko {absences} nieobecności", 2))

            # Powtórzone klasy
            if failures > 0:
                czynniki_ryzyka.append(("Powtórzone klasy", f"{failures}", 3))
            else:
                czynniki_ochronne.append(("Historia", "Brak powtórzonych klas", 1))

            # Czas nauki
            study_labels = ["<2h", "2-5h", "5-10h", ">10h"]
            if studytime == 1:
                czynniki_ryzyka.append(("Czas nauki", f"{study_labels[studytime-1]}/tydzień (mało)", 2))
            elif studytime >= 3:
                czynniki_ochronne.append(("Czas nauki", f"{study_labels[studytime-1]}/tydzień", 2))

            # Alkohol
            alcohol_total = Dalc + Walc
            if alcohol_total >= 6:
                czynniki_ryzyka.append(("Alkohol", f"Wysoki poziom ({Dalc}+{Walc}/10)", 3))
            elif alcohol_total >= 4:
                czynniki_ryzyka.append(("Alkohol", f"Podwyższony ({Dalc}+{Walc}/10)", 2))
            elif alcohol_total <= 2:
                czynniki_ochronne.append(("Styl życia", "Niskie spożycie alkoholu", 1))

            # Wychodzenie vs nauka
            if goout >= 4 and studytime <= 2:
                czynniki_ryzyka.append(("Balans", f"Dużo wychodzi ({goout}/5), mało się uczy", 2))

            # Wsparcie
            if schoolsup == 'yes':
                czynniki_ochronne.append(("Wsparcie szkoły", "Aktywne", 2))
            elif risk_probability > 0.3:
                czynniki_ryzyka.append(("Wsparcie szkoły", "Brak", 1))

            if famsup == 'yes':
                czynniki_ochronne.append(("Wsparcie rodziny", "Aktywne", 2))
            elif risk_probability > 0.3:
                czynniki_ryzyka.append(("Wsparcie rodziny", "Brak", 1))

            # Wykształcenie rodziców
            parent_edu_avg = (Medu + Fedu) / 2
            if parent_edu_avg >= 3:
                czynniki_ochronne.append(("Wykształcenie rodziców", "Średnie lub wyższe", 2))
            elif parent_edu_avg <= 1:
                czynniki_ryzyka.append(("Wykształcenie rodziców", "Niskie", 1))

            # Aspiracje
            if higher == 'yes':
                czynniki_ochronne.append(("Motywacja", "Chce studiować", 2))
            else:
                czynniki_ryzyka.append(("Motywacja", "Nie planuje studiów", 2))

            # Internet
            if internet == 'yes':
                czynniki_ochronne.append(("Zasoby", "Dostęp do internetu", 1))
            else:
                czynniki_ryzyka.append(("Zasoby", "Brak internetu w domu", 1))

            # Relacje rodzinne
            if famrel >= 4:
                czynniki_ochronne.append(("Relacje rodzinne", f"Dobre ({famrel}/5)", 1))
            elif famrel <= 2:
                czynniki_ryzyka.append(("Relacje rodzinne", f"Słabe ({famrel}/5)", 2))

            # Wyświetlenie w dwóch kolumnach
            col1, col2 = st.columns(2)

            with col1:
                st.write("**Czynniki ryzyka:**")
                if czynniki_ryzyka:
                    czynniki_ryzyka.sort(key=lambda x: x[2], reverse=True)
                    for nazwa, wartosc, waga in czynniki_ryzyka:
                        st.write(f"• **{nazwa}:** {wartosc}")
                else:
                    st.write("Brak znaczących czynników ryzyka")

            with col2:
                st.write("**Czynniki ochronne:**")
                if czynniki_ochronne:
                    czynniki_ochronne.sort(key=lambda x: x[2], reverse=True)
                    for nazwa, wartosc, waga in czynniki_ochronne:
                        st.write(f"• **{nazwa}:** {wartosc}")
                else:
                    st.write("Brak znaczących czynników ochronnych")

            st.markdown("---")

            # SPERSONALIZOWANE ZALECENIA 
            st.subheader("Zalecenia dla tego ucznia")

            zalecenia_pilne = []
            zalecenia_wazne = []
            zalecenia_dodatkowe = []

            # Analiza nieobecności
            if absences > 20:
                zalecenia_pilne.append({
                    "tytul": "Frekwencja - interwencja pilna",
                    "opis": f"Uczeń ma {absences} nieobecności, co jest alarmująco wysoką liczbą.",
                    "dzialania": [
                        "Natychmiastowa rozmowa z uczniem o przyczynach nieobecności",
                        "Spotkanie z rodzicami/opiekunami",
                        "Wdrożenie codziennego monitorowania obecności",
                        "Rozważenie współpracy z poradnią psychologiczno-pedagogiczną"
                    ]
                })
            elif absences > 10:
                zalecenia_wazne.append({
                    "tytul": "Frekwencja - monitorowanie",
                    "opis": f"Uczeń ma {absences} nieobecności, co wymaga uwagi.",
                    "dzialania": [
                        "Rozmowa z uczniem o przyczynach nieobecności",
                        "Cotygodniowe sprawdzanie frekwencji",
                        "Informowanie rodziców o nieobecnościach"
                    ]
                })

            # Analiza powtórzonych klas
            if failures >= 2:
                zalecenia_pilne.append({
                    "tytul": "Historia edukacyjna - wsparcie intensywne",
                    "opis": f"Uczeń powtarzał klasę {failures} razy, co wskazuje na poważne trudności w nauce.",
                    "dzialania": [
                        "Diagnoza przyczyn niepowodzeń (trudności w nauce, problemy osobiste)",
                        "Indywidualny plan edukacyjny",
                        "Zajęcia wyrównawcze z kluczowych przedmiotów",
                        "Rozważenie badania w poradni psychologiczno-pedagogicznej"
                    ]
                })
            elif failures == 1:
                zalecenia_wazne.append({
                    "tytul": "Historia edukacyjna",
                    "opis": "Uczeń powtarzał klasę, co może wskazywać na trudności w nauce.",
                    "dzialania": [
                        "Zajęcia wyrównawcze z przedmiotów sprawiających trudności",
                        "Regularne sprawdzanie postępów",
                        "Wsparcie w technikach uczenia się"
                    ]
                })

            # Analiza czasu nauki
            if studytime == 1:
                zalecenia_wazne.append({
                    "tytul": "Czas nauki",
                    "opis": "Uczeń poświęca mniej niż 2 godziny tygodniowo na naukę w domu.",
                    "dzialania": [
                        "Warsztaty z zarządzania czasem",
                        "Ustalenie planu nauki z uczniem",
                        "Sprawdzanie odrabiania prac domowych",
                        "Zachęcanie do korzystania ze świetlicy/biblioteki"
                    ]
                })
            elif studytime == 2 and risk_probability > 0.3:
                zalecenia_dodatkowe.append({
                    "tytul": "Zwiększenie czasu nauki",
                    "opis": "Przy obecnym poziomie ryzyka warto zachęcić do większego zaangażowania w naukę.",
                    "dzialania": [
                        "Rozmowa o znaczeniu systematycznej nauki",
                        "Pomoc w organizacji czasu"
                    ]
                })

            # Analiza alkoholu
            if alcohol_total >= 6:
                zalecenia_pilne.append({
                    "tytul": "Styl życia - interwencja",
                    "opis": f"Niepokojąco wysoki poziom spożycia alkoholu (tydzień: {Dalc}/5, weekend: {Walc}/5).",
                    "dzialania": [
                        "Rozmowa z pedagogiem/psychologiem szkolnym",
                        "Kontakt z rodzicami w tej sprawie",
                        "Rozważenie skierowania do specjalisty",
                        "Program profilaktyczny"
                    ]
                })
            elif alcohol_total >= 4:
                zalecenia_wazne.append({
                    "tytul": "Styl życia",
                    "opis": "Podwyższony poziom spożycia alkoholu.",
                    "dzialania": [
                        "Rozmowa wychowawcza",
                        "Włączenie do programu profilaktycznego",
                        "Monitorowanie sytuacji"
                    ]
                })

            # Analiza wychodzenia
            if goout >= 4 and studytime <= 2:
                zalecenia_wazne.append({
                    "tytul": "Balans życiowy",
                    "opis": f"Uczeń często wychodzi z przyjaciółmi ({goout}/5), ale poświęca mało czasu na naukę.",
                    "dzialania": [
                        "Rozmowa o priorytetach i zarządzaniu czasem",
                        "Ustalenie zasad: nauka przed rozrywką",
                        "Angażowanie w pozytywne aktywności pozalekcyjne"
                    ]
                })

            # Analiza wsparcia
            if schoolsup == 'no' and famsup == 'no' and risk_probability > 0.3:
                zalecenia_wazne.append({
                    "tytul": "Brak wsparcia",
                    "opis": "Uczeń nie otrzymuje wsparcia edukacyjnego ani ze szkoły, ani z domu.",
                    "dzialania": [
                        "Włączenie do programu wsparcia szkolnego",
                        "Przydzielenie tutora/mentora",
                        "Nawiązanie regularnego kontaktu z rodzicami",
                        "Rozważenie świetlicy lub zajęć pozalekcyjnych"
                    ]
                })
            elif schoolsup == 'no' and risk_probability > 0.5:
                zalecenia_dodatkowe.append({
                    "tytul": "Wsparcie szkolne",
                    "opis": "Uczeń nie korzysta ze wsparcia szkoły.",
                    "dzialania": [
                        "Zaproponowanie zajęć wyrównawczych",
                        "Informacja o dostępnych formach pomocy"
                    ]
                })

            # Analiza wykształcenia rodziców
            if parent_edu_avg <= 1 and risk_probability > 0.3:
                zalecenia_dodatkowe.append({
                    "tytul": "Wsparcie domowe",
                    "opis": "Niskie wykształcenie rodziców może ograniczać możliwość pomocy w nauce.",
                    "dzialania": [
                        "Zapewnienie dodatkowego wsparcia w szkole",
                        "Korepetycje lub mentor rówieśniczy",
                        "Materiały do samodzielnej nauki"
                    ]
                })

            # Analiza aspiracji
            if higher == 'no':
                zalecenia_dodatkowe.append({
                    "tytul": "Motywacja i aspiracje",
                    "opis": "Uczeń nie planuje kontynuować nauki po szkole.",
                    "dzialania": [
                        "Rozmowa o planach zawodowych",
                        "Prezentacja możliwości kształcenia zawodowego",
                        "Spotkanie z doradcą zawodowym"
                    ]
                })

            # Analiza internetu
            if internet == 'no' and risk_probability > 0.3:
                zalecenia_dodatkowe.append({
                    "tytul": "Dostęp do zasobów",
                    "opis": "Brak internetu w domu może utrudniać naukę.",
                    "dzialania": [
                        "Udostępnienie materiałów w formie papierowej",
                        "Dostęp do komputerów w szkole/bibliotece",
                        "Informacja o punktach z darmowym WiFi"
                    ]
                })

            # Domyślne zalecenia jeśli brak konkretnych
            if not zalecenia_pilne and not zalecenia_wazne and not zalecenia_dodatkowe:
                if risk_probability > 0.7:
                    zalecenia_pilne.append({
                        "tytul": "Ogólna interwencja",
                        "opis": "Wysoki poziom ryzyka wymaga natychmiastowych działań.",
                        "dzialania": [
                            "Konsultacja z pedagogiem i psychologiem szkolnym",
                            "Opracowanie indywidualnego planu wsparcia",
                            "Spotkanie z rodzicami w ciągu tygodnia",
                            "Cotygodniowe monitorowanie postępów"
                        ]
                    })
                elif risk_probability > 0.3:
                    zalecenia_wazne.append({
                        "tytul": "Monitorowanie",
                        "opis": "Średni poziom ryzyka wymaga regularnej obserwacji.",
                        "dzialania": [
                            "Regularne sprawdzanie postępów (co 2 tygodnie)",
                            "Wczesna reakcja na sygnały ostrzegawcze",
                            "Utrzymywanie kontaktu z rodzicami"
                        ]
                    })
                else:
                    zalecenia_dodatkowe.append({
                        "tytul": "Utrzymanie poziomu",
                        "opis": "Niskie ryzyko - kontynuacja dotychczasowych metod.",
                        "dzialania": [
                            "Okresowe monitorowanie (raz w miesiącu)",
                            "Wzmacnianie dobrych nawyków",
                            "Docenianie postępów ucznia"
                        ]
                    })

            # Wyświetlenie zaleceń w expanderach
            if zalecenia_pilne:
                st.subheader("DZIAŁANIA PILNE")
                for z in zalecenia_pilne:
                    with st.expander(z['tytul'], expanded=True):
                        st.write(z['opis'])
                        st.write("**Zalecane działania:**")
                        for d in z['dzialania']:
                            st.write(f"- {d}")

            if zalecenia_wazne:
                st.subheader("DZIAŁANIA WAŻNE")
                for z in zalecenia_wazne:
                    with st.expander(z['tytul']):
                        st.write(z['opis'])
                        st.write("**Zalecane działania:**")
                        for d in z['dzialania']:
                            st.write(f"- {d}")

            if zalecenia_dodatkowe:
                st.subheader("ZALECENIA DODATKOWE")
                for z in zalecenia_dodatkowe:
                    with st.expander(z['tytul']):
                        st.write(z['opis'])
                        st.write("**Zalecane działania:**")
                        for d in z['dzialania']:
                            st.write(f"- {d}")

            # Podsumowanie
            st.markdown("---")
            st.subheader("Podsumowanie")

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Ryzyko", label.replace(" RYZYKO", ""))
            with col2:
                total_zalecen = len(zalecenia_pilne) + len(zalecenia_wazne) + len(zalecenia_dodatkowe)
                st.metric("Liczba zaleceń", total_zalecen)
            with col3:
                if risk_probability > 0.70:
                    priorytet = "PILNY"
                elif risk_probability > 0.55:
                    priorytet = "WAŻNY"
                else:
                    priorytet = "STANDARDOWY"
                st.metric("Priorytet działań", priorytet)


        except Exception as e:
            st.error(f"Błąd predykcji: {str(e)}")
            st.error("Sprawdź czy wszystkie cechy są poprawnie zdefiniowane")
            with st.expander("Szczegóły błędu"):
                st.code(str(e))

else:
    st.error("Model nie zaladowany. Uruchom: python modele.py")


st.markdown("---")
st.markdown("""
<div style='text-align: center; font-size: 12px; color: #666;'>
    <p style='margin: 4px 0;'><strong>System Predykcji Ryzyka Niepowodzenia Szkolnego</strong></p>
    <p style='margin: 4px 0;'>Dataset: UCI Student Performance | Algorytm: Random Forest</p>
    <p style='margin: 4px 0;'>Praca inzynierska | Agata Stramska, 2026</p>
</div>
""", unsafe_allow_html=True)