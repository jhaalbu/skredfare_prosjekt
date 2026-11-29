# Skredfareprosjekt

[06_samanlikning_baseline.ipynb](06_samanlikning_baseline.ipynb) samanliknar
varsla i `grunnlag.duckdb` med 43-feature-modellen i HTML-kartet på same
1 328 vegar, 06–06-døgn og 53 positive vegdagar i 2025. Databasen blir lesen
skriveverna; den opphavlege `baseline.ipynb` blir ikkje endra. NVE-eksporten
på gult+ fangar 37/53 (69,81 %) med 3,63 % prioritert km-døgn, mot ML sine
38/53 (71,70 %) med 6,97 %. Begge fangar 36; berre NVE fangar éin, berre ML to.

Dette er ei samanlikning i ettertid: éin versjon per varselserie er lagra,
og 26 av dei 30 relevante 2025-radene er publiserte etter gyldigstart.
Manglande treff er ikkje dokumenterte grøne vurderingar. Notebooken viser
dekningskontroll og daglege vegandelar med positive vegdagar som søyler.
Han krev `duckdb`, `shapely`, `pyarrow`, `pandas`, `numpy` og `matplotlib`.
Resultat og kjeldefingeravtrykk blir lagra i
[assets/nve_samanlikning_2025.json](assets/nve_samanlikning_2025.json).
Kontrollane kan køyrast med
`.venv/Scripts/python.exe tests/check_nve_samanlikning.py`.

Start med [01_data_og_eda.ipynb](01_data_og_eda.ipynb). Notebooken lastar inn
treningsåret 2023, dei 63 døgnlaga som historikk og elleve grunnkolonnar.
I tillegg kjem 21 perfekt-prognose-features for det valde parametersettet.
EDA-en viser katalogen over alle 83 temalag, datakvalitet, fordelingar,
sesong og korrelasjonar, med korte forklaringar mellom cellene.

Gå vidare med [02_baseline_regresjon.ipynb](02_baseline_regresjon.ipynb).
Han har **43 features: 22 historikkparametrar og 21 perfekt-prognose-variantar**.
`aktsemd_del` er statisk. Alle dei 21 dynamiske parametrane får ein ny variant,
og historikken blir behalden. Dette gjeld dei valde parametrane, ikkje alle
83 laga i arkivet. Notebooken samanliknar konstant snitt, lineær regresjon,
logistisk regresjon og XGBoost med heile 2015–2023 til trening og den
oppgitte 2024-perioden til validering. 2025-fasiten blir ikkje brukt her.

Begge notebookane brukar funksjonen `legg_til_alle_perfekte_prognosar` i
[scripts/vaerfeatures.py](scripts/vaerfeatures.py). Tidspunkta er uttrykkelege:

- `rr_neste24h_perfekt` og `tm_neste24h_perfekt`: sum/middel over åtte komplette
  3-timarsblokker mellom D kl. 06 UTC og D+1 kl. 06.
- `rr_neste3h_perfekt` og `rr_neste6h_perfekt`: nedbør dei første 3/6 timane etter D06.
- 17 `*_slutt24h_perfekt`: lagra produktverdi med tidsstempel D+1 kl. 06 UTC.
  Tilstandar, indeksar og vind blir tekne inn direkte med opphavleg eining.
  Fleirdøgnprodukt beheld sitt vindauge. Dei blir ikkje summerte som nedbør.

Døgnlaga sitt sluttstempel er ein **eksperimentkonvensjon**; arkivet stadfestar
ikkje gyldigheitsperioden for kvart produkt. Før operativ bruk må denne
koplinga og publiseringstida verifiserast per lag. Dei historiske filene
har ikkje utferdingstid eller prognosekøyring. Resultata er derfor eit
**perfekt-prognose-eksperiment for vêr og hydrologi**, ikkje dokumentert
prestasjon med faktiske prognosar. NVE lagar også hydrologiske prognosekart
frå vêrprognosar; sjå [NVE si forklaring](https://www.nve.no/media/11983/hvordan-lages-vannkartene-i-senorge-og-xgeo.pdf).

[Featureoversikta](assets/perfekt_featureoversikt.csv) har namn, einingar og
tidsgrunnlag for alle dei 21 nye featurane. Historikkvariantane `_lag1d`
beheld tidsstempelet eitt døgn før D06. EDA-en har fleire kolonnar enn modellen.

Baseline viser AP, ROC-AUC, RMSE, precision–recall og relativ gain.
Hovudmålet er minste vegandel (km-døgn) ved 70 prosent treffgrad.
80, 90 og 95 prosent er med som samanlikningsscenario, med oversette positive
vegdagar og dagleg arbeidsmengd.

Punkt 17–21 prøver åtte XGBoost-oppsett med tre tidsordna treningsfoldar og 14
dagars avstand ved foldgrensene. Parameterane blir valde etter lågaste
gjennomsnittlege vegandel ved minst 70 prosent treff i foldane. Vinnaren blir
trent på heile 2015–2023, og 70 %-terskelen blir vald på 2024. Søket tek nokre minutt.

Opne notebooken i VS Code eller Jupyter, vel Python-miljøet `.venv`, og køyr
cellene ovanfrå og ned. Notebooken forklarer også korleis du installerer dei
nødvendige pakkane dersom du brukar eit anna miljø.

Datagrunnlaget er forklart i `datapakke_skredfare/README.md`.
Dei nye laga er dokumenterte i `datapakke_skredfare/data/vaer/temalag/README.md`.
`oppgave_jh.ipynb` er referansen for arbeidsmåten.

## Vestland som éin region

[03_fylkesmodell_vestland.ipynb](03_fylkesmodell_vestland.ipynb) lagar éi rad per
fylkesdøgn. Vêrcellene blir samla med gjennomsnitt, 90-persentil og maksimum.
Målet er færrast merkte døgn ved minst 70 prosent treff på positive fylkesdøgn.
Notebooken har nye treningsfoldar, terskelval på 2024, historisk test på 2025 og
eit datoveljarstyrt kart som fargelegg heile fylket.

Fasiten er framleis vegtilknytte skredregistreringar, og dekkjer ikkje alle skred
utanfor vegnettet. Usikre negative døgn blir ikkje brukte i tilpassing eller evaluering.
Fylkesgrensa i `assets/vestland_fylke.json` kjem frå Kartverket og blir berre brukt til vising.

## Eksperiment med observert vêr som perfekt prognose

[05_perfekt_vaerprognose_veg.ipynb](05_perfekt_vaerprognose_veg.ipynb) er
det tidlegare eksperimentet med perfekt nedbør og temperatur. Han samanliknar dei 22 opphavlege
featurane med dei same 22 pluss nedbørssum og middeltemperatur gjennom
targetdøgnet, frå kl. 06 UTC til kl. 06 neste dag. To referansemodellar held
dei gamle XGBoost-innstillingane. Eit nytt søk prøver åtte oppsett med dei
24 featurane på tre tidsfoldar frå 2015–2023, med 14 døgn avstand ved grensene.
Vinnaren har minst gjennomsnittleg vegandel ved minst 70 prosent treff i foldane.
Alle tre modellar får kvar sin 70 %-terskel frå 2024, låst i samanlikninga på 2025.
Årsplottet viser dagleg vegandel og rapporterte skredepisodar som søyler på ei
eiga teljeakse. Episodane er kopla til same utval av evaluerbare vegdagar.

[04_perfekt_vaerprognose_fylke.ipynb](04_perfekt_vaerprognose_fylke.ipynb)
gjer det same på fylkesnivå. Dei to nye vêrparametrane får gjennomsnitt, p90
og maksimum over unike vêrceller, slik at modellen får 66 features totalt.

Begge notebookane brukar medvite observert framtidig vêr som om det var ein
perfekt prognose. Det er eit historisk eksperiment med framtidsinformasjon,
og må ikkje tolkast som dokumentert prestasjon med ekte vêrprognosar.
Notebookane oppdaterer ikkje HTML-kartet automatisk. Notebook 01 og 02 brukar no
det utvida 43-feature-oppsettet; 04 og 05 bevarer dei tidlegare samanlikningane.

## Kartvising av teståret 2025

[Opne den private kartsida](https://skredfare-vegnett-2025.pairedraven8.chatgpt.site).
Tilgang krev innlogging med eigaren sin ChatGPT-konto.

[nettkart-2025](nettkart-2025/README.md) viser modellprioritert vegnett dag for dag,
frå 4. januar til 31. desember 2025. Modellen og terskelen er frosne frå arbeidet
med 2015–2024. Kartet har datoveljar, avspeling, søk etter veg og eit valfritt
historisk fasitlag. Sjå kartmappa si README for lokal køyring og oppbygging av data.

[github-pages/index.html](github-pages/index.html) viser no den CV-valde
vegmodellen med dei 43 featurane frå notebook 02: 22 historikkfeatures og 21
perfekt-prognose-variantar av vêr og hydrologi. Terskelen frå 2024 er
`0.0001847731036832556`. I 2025 fangar han 38/53 positive vegdagar (71,70 %)
med 6,97 % prioritert km-døgn i utvalet med brukbar fasit. Ho er pakka som éi sjølvstendig HTML-fil med Kartverket
sitt gråtonekart. Last opp fila som `index.html` til GitHub Pages; sjå
[rettleiinga](github-pages/README.md). Berre bakgrunnskartet treng nett.


## Kontroll av prognosefeatures

Køyr `.venv/Scripts/python.exe tests/check_all_perfect_features.py` frå prosjektmappa.
Kontrollen testar årsskifte, dei første 3/6 timane, ufullstendige vindauge,
kopling til nøyaktig sluttstempel, delte vêrceller, radrekkjefølgje og at
fasiten ikkje påverkar featureverdiane.

Notebook 02 sin CV-valde 43-feature-modell er lagra separat i
`assets/alle_perfekte_vegmodell.json` med terskel, featureliste og periodar i
`assets/alle_perfekte_vegmodell_config.json`. HTML-eksporten er oppdatert med denne
43-feature-modellen og den låste terskelen frå 2024.
