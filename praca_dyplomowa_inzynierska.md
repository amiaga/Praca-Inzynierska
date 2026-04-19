# PRACA DYPLOMOWA INŻYNIERSKA

**Autor:** Agata Stramska  
**Promotor:** dr hab. Tomasz Dzido, prof. UMG  
**Numer albumu:** 49350  
**Specjalność:** Aplikacje Internetowe i Mobilne  
**Uczelnia:** Uniwersytet Morski w Gdyni, Wydział Elektryczny, Katedra Systemów Informacyjnych  
**Rok:** 2026

---

## Temat pracy

**W języku polskim:**  
Wykorzystanie analizy danych oraz modeli uczenia maszynowego w problemach społecznych

**W języku angielskim:**  
The Use of Data Analysis and Machine Learning Models in Addressing Social Problems

---

## Cel pracy

Celem mojej pracy inżynierskiej jest zaprojektowanie oraz implementacja kompletnego systemu analitycznego, służącego do wczesnego identyfikowania uczniów zagrożonych niepowodzeniem szkolnym. System ma spełniać rolę narzędzia, którego zadaniem będzie realne wsparcie w przeciwdziałaniu nierównościom edukacyjnym. Kluczowym założeniem jest transformacja surowych danych w użyteczną wiedzę, dostarczając niezbędny informacji do podejmowania świadomych i skutecznych działań interwencyjnych.

### Cele szczegółowe:

1. **Zbudowanie precyzyjnego modelu uczenia maszynowego.** Skupię się na zaawansowanych metodach zespołowych, takich jak Lasy Losowe oraz XGBoost.

2. **Stworzenie funkcjonalnej i interaktywnej aplikacji.** Przekształcę skomplikowany model w proste i użyteczne narzędzie dla końcowego użytkownika. Zaprogramuję aplikację webową w technologii Streamlit. Będzie ona pełnić rolę interaktywnego dashboardu, który w przystępny sposób wizualizuje dane i wyniki predykcji.

3. **Umożliwienie symulacji interwencji.** Wyposażę aplikację w moduł symulacyjny. Pozwala on na interaktywne sprawdzenie, jak potencjalne działania, takie jak na przykład poprawa frekwencji czy dodatkowe wsparcie w nauce mogą wpłynąć na prognozowany poziom ryzyka zagrożenia ucznia.

---

## Stan wiedzy na świecie

### Predykcja niepowodzeń szkolnych - przegląd międzynarodowy

#### Pionierskie badania (2004-2010)

- **Kotsiantis et al.** (2004) po raz pierwszy zastosowali uczenie maszynowe w edukacji.
- **Cortez i Silva** (2008) stworzyli fundamentalny zbiór danych 1044 uczniów. To moja praca bazowa. Zidentyfikowali kluczowe czynniki: porażki, absencje, wykształcenie rodziców.
- **Romero i Ventura** (2010) zdefiniowali Educational Data Mining.

#### Rozwój metod (2016-2020)

- **Chen i Guestrin** (2016) stworzyli XGBoost. Ten algorytm nie istniał w 2008 roku.
- **Márquez-Vera et al.** (2016) osiągnęli F1-score 0.73 na 670 uczniach.
- **Fernandes et al.** (2019) przebadali 27,000 uczniów w Brazylii. Wynik: AUC 0.84

#### Trendy (2020-2024)

- **Romero i Ventura** (2020): wzrost z 165 do 500+ prac. Ensemble methods to nowy standard. Brak prac o fairness.

**Podsumowanie:** Najlepsze cechy to wykształcenie rodziców, absencje i porażki. Najlepsze algorytmy to Random Forest i XGBoost. Typowe wyniki: F1-score 0.70-0.85, AUC 0.75-0.90.

---

### Fairness w uczeniu maszynowym i mój wkład

#### Fundamenty fairness (2012-2019)

- **Dwork et al.** (2012) zdefiniowali fairness w ML.
- **Hardt et al.** (2016) wprowadzili Equal Opportunity. To metryka którą stosuję w mojej pracy.
- **O'Neil** (2016): algorytmy utrwalają nierówności zamiast je zmniejszać.
- **Barocas et al.** (2019) napisali podręcznik o fairness.

#### Fairness w edukacji (2020-2022)

- **Lee i Kizilcec** (2020) przebadali 40,000 studentów. Kluczowe odkrycie: trade-off między dokładnością a sprawiedliwością jest nieunikniony. Różnica 5 punktów procentowych jest akceptowalna.
- **Baker i Hawn** (2021): tylko 5-10% prac EDM bada fairness. To luka badawcza.

#### Luki badawcze

1. Cortez i Silva nie badali fairness
2. XGBoost nie istniał w 2008
3. Brak praktycznych narzędzi
4. Tylko 5-10% bada fairness

#### Mój wkład

1. Pierwsza analiza fairness na UCI Dataset
2. Wykorzystanie XGBoost
3. Equal Opportunity dla 2 wymiarów
4. Aplikacja webowa dla nauczycieli

**TEZA:** F1-score > 0.75 + Equal Opportunity ≤ 5 p.p.

*Połączenie wysokiej skuteczności ze sprawiedliwością algorytmiczną to będzie mój unikalny wkład do Educational Data Mining.*

---

## Spis treści

### WSTĘP

### 1. KONTEKST TEORETYCZNY I PRZEGLĄD LITERATURY
*Status: UKOŃCZONY*

- 1.1. Nierówności edukacyjne jako problem społeczny
- 1.2. Analiza danych w edukacji: Od Educational Data Mining do Learning Analytics
- 1.3. Uczenie maszynowe w prognozowaniu ryzyka szkolnego
- 1.4. Etyczne wyzwania w modelowaniu predykcyjnym: Problem stronniczości i sprawiedliwości

### 2. METODOLOGIA BADAŃ
*Deadline: 01.12.2025*

- 2.1. Charakterystyka zbiorów danych
- 2.2. Przygotowanie danych
- 2.3. Definicja problemu predykcyjnego
- 2.4. Metodologia ewaluacji modeli
- 2.5. Wybór algorytmów uczenia maszynowego

### 3. BUDOWA I EWALUACJA MODELU PREDYKCYJNEGO
*Deadline: 20.12.2025*

- 3.1. Proces trenowania modeli
- 3.2. Wyniki modeli bazowych
- 3.3. Analiza sprawiedliwości algorytmicznej modeli bazowych
- 3.4. Techniki mitygacji stronniczości
- 3.5. Model finalny
- 3.6. Interpretowalność modelu

### 4. IMPLEMENTACJA APLIKACJI WEBOWEJ
*Deadline: 10.01.2026*

- 4.1. Założenia projektowe aplikacji
- 4.2. Architektura techniczna systemu
- 4.3. Komponenty funkcjonalne aplikacji
- 4.4. Interfejs użytkownika
- 4.5. Aspekty techniczne implementacji

### 5. EWALUACJA I WALIDACJA SYSTEMU
*Deadline: 17.01.2026*

- 5.1. Metodologia testowania
- 5.2. Wyniki testów skuteczności predykcyjnej
- 5.3. Analiza scenariuszy interwencji
- 5.4. Ewaluacja aspektów etycznych

### 6. DYSKUSJA I WNIOSKI
*Deadline: 30.01.2026*

- 6.1. Interpretacja wyników
- 6.2. Ograniczenia badania
- 6.3. Implikacje praktyczne
- 6.4. Implikacje teoretyczne i naukowe
- 6.5. Kierunki dalszych badań

### PODSUMOWANIE

---

## Wykaz literatury

1. Bourdieu, P. (1986). The Forms of Capital. In J. G. Richardson (Ed.), *Handbook of Theory and Research for the Sociology of Education* (pp. 241-258). New York: Greenwood.  
   https://www.scirp.org/reference/referencespapers?referenceid=2966658

2. Romero, C. i Ventura, S. (2020). Educational data mining and learning analytics: An updated survey. *WIREs Data Min. Knowl. Discov.*, 10(3), e1355.  
   doi: 10.1002/widm.1355

3. O'Neil, C. (2016). *Weapons of Math Destruction: How Big Data Increases Inequality and Threatens Democracy*. USA: Crown Publishing Group.

4. Cortez, P., & Silva, A. M. G. (2008). Using Data Mining to Predict Secondary School Student Performance. In A. Brito, & J. Teixeira (Eds.), *Proceedings of 5th Annual Future Business Technology Conference*, Porto, 5-12.  
   https://www.scirp.org/reference/referencespapers?referenceid=1343240

5. OECD. Equity in Education.  
   https://www.oecd.org/en/publications/equity-in-education_9789264073234-en.html

6. Coleman, J. S. i Others, A. (1966). Equality of Educational Opportunity.  
   https://eric.ed.gov/?id=ED012275

7. Hattie, J. Visible learning: A synthesis of over 800 meta-analyses relating to achievement.  
   https://www.researchgate.net/publication/263219655

8. Learning analytics and educational data mining: Towards communication and collaboration. *ResearchGate*.  
   https://www.researchgate.net/publication/254462827

9. Hastie, T., Tibshirani, R., i Friedman, J. (2009). *The Elements of Statistical Learning*. Springer Series in Statistics. New York, NY: Springer.  
   doi: 10.1007/978-0-387-84858-7

10. Chen, T. i Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (KDD '16), 785–794.  
    doi: 10.1145/2939672.2939785

11. Barocas, S., Hardt, M., & Narayanan, A. (2019). *Fairness and Machine Learning*. MIT Press.  
    https://www.scirp.org/reference/referencespapers?referenceid=3614746

12. Lee, H. i Kizilcec, R. F. (2020). Evaluation of Fairness Trade-offs in Predicting Student Success. arXiv:2007.00088.  
    doi: 10.48550/arXiv.2007.00088

13. Hardt, M., Price, E., i Srebro, N. (2016). Equality of Opportunity in Supervised Learning. arXiv:1610.02413.  
    doi: 10.48550/arXiv.1610.02413
