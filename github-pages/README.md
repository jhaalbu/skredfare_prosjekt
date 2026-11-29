# Kartet som éi HTML-fil

`index.html` viser den CV-valde vegmodellen med **43 features** frå notebook 02:
22 historikkfeatures og 21 perfekt-prognose-variantar av dei valde vêr- og
hydrologiparametrane. `aktsemd_del` er statisk. Modelldøgnet går frå kl. 06 UTC
til kl. 06 neste dag. Dette er eit historisk eksperiment med framtidsinformasjon.

Nedbør neste 3/6 timar gjeld dei første 3/6 timane av døgnet. Nedbørssum og
middeltemperatur neste døgn kjem frå åtte komplette 3-timarsblokker. Dei 17
andre døgnprodukta blir henta direkte med stempel kl. 06 neste dag;
gyldigheitsvindauget må stadfestast per produkt. Tilstandar og indeksar blir
ikkje summerte som nedbør.
Fila inneheld kartbibliotek, utforming, veggeometri, modellskårar og fasit.
Datoveljar, avspeling og vegsøk
er med. Berre bakgrunnskartet blir henta frå nettet: Kartverket sitt
[Topo gråtone](https://cache.kartverket.no/), med synleg kjeldetilvising i kartet.

## Legg på GitHub Pages

1. Last opp **berre `index.html`** til rota i GitHub-repositoriet du vil bruke.
2. Opne **Settings → Pages** i repositoriet.
3. Vel **Deploy from a branch**, greina du lasta opp til (vanlegvis `main`),
   og **/(root)**. Trykk **Save**.
4. Opne adressa GitHub viser når sida er publisert.

Du treng ingen Python-server, byggesteg eller ekstra datafiler. Sida fungerer
også under ei prosjektadresse som `https://brukarnamn.github.io/prosjektnamn/`.
Du kan opne HTML-fila direkte i nettlesaren for å prøve henne først.

Dette er ein eigen eksport utan innloggingskravet til den private kartsida.
HTML-eksporten brukar Kartverket sitt bakgrunnskart. Dei eldre modellresultata
i `nettkart-2025/dist` høyrer til den opphavlege visinga med 22 historikkfeatures.

Modellen er trent på 2015–2023 med 200 tre, djupn 2 og `min_child_weight=5`.
Hyperparameterane er valde frå tre tidsfoldar. Den låste terskelen frå 2024 er
`0.0001847731036832556`. I 2025 fangar modellen 38 av 53 positive vegdagar
(71,70 %) med 6,97 % prioritert km-døgn i det evaluerbare utvalet.
Kartet viser også prediksjonar for vegdagar med usikker fasit dersom input finst.
Ekte prognosefeil er ikkje målte, og 2025 er ikkje ein urørt test.

[GitHub si rettleiing for publisering](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site).

## Oppdater eksporten etter endringar

Køyr frå prosjektmappa:

```powershell
.venv/Scripts/python.exe scripts/prepare_perfect_map.py
.venv/Scripts/python.exe scripts/export_html.py
```

Den frosne modellen og konfigurasjonen ligg i `assets/alle_perfekte_vegmodell.json`
og `assets/alle_perfekte_vegmodell_config.json`. Dataskriptet les berre 2025-dataa og
vêrhistorikk ved periodegrensene, predikerer utan bruk av fasiten og lagrar
kartmatrisene i `.uv-cache/alle_perfekte_veg_kartdata`. Det trenar ikkje ein ny modell.

Første eksport hentar fem små ikon frå Leaflet 1.9.4 og mellomlagrar dei i
`.uv-cache`. Seinare eksportar brukar dei lagra ikona.
