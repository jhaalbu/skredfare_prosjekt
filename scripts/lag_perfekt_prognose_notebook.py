"""Create the readable, standalone county-day perfect-weather experiment."""
from pathlib import Path
from textwrap import dedent
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
source = nbf.read(ROOT / '03_fylkesmodell_vestland.ipynb', as_version=4)
nb = nbf.v4.new_notebook(metadata=source.metadata)


def md(text):
    nb.cells.append(nbf.v4.new_markdown_cell(dedent(text).strip()))


def code(text):
    nb.cells.append(nbf.v4.new_code_cell(dedent(text).strip()))


md('''
    # Fylkesmodell med observert vêr som «perfekt prognose»

    Me undersøker kva vêret **i sjølve skreddøgnet** tilfører fylkesmodellen.
    Dette er eit medvite eksperiment med framtidsinformasjon, ikkje ein test
    av ei ekte vêrprognose eller eit operativt varsel.

    Me samanliknar to XGBoost-modellar:

    | Modell | Input |
    |---|---|
    | Historikk | Dei same 60 featurane som i notebook 03 |
    | Historikk + perfekt vêr | Dei 60 + nedbør og temperatur i dei neste 24 timane |

    Dei to nye vêrparametrane får gjennomsnitt, p90 og maksimum over dei same
    unike vêrcellene. Det gir **6 nye features, 66 totalt**.
    Me brukar same modellinnstillingar og dei same radene i begge oppsett.
    Kvar modell får sin eigen 70 %-terskel frå 2024, låst før samanlikninga på 2025.

    Ei eventuell betring viser nytten av denne framtidige vêrinformasjonen i
    eksperimentet. Ho dokumenterer ikkje kva ein modell med usikre prognosar
    vil oppnå, og er ingen garantert øvre grense for modellprestasjon.
    2025 er no også brukt til utforsking og er ikkje ein urørt test.

    Køyr frå prosjektmappa med `.venv` som kernel, ovanfrå og ned.
''')
md('''
    ## 1. Oppsett

    Me held fast på fylkesoppgåva: minst éin rapportert positiv vegdag i
    Vestland-utvalet. Fasit og vêrceller dekkjer det vegtilknytte utvalet,
    ikkje alle skred eller alle delar av fylket.

    Ved manglande pakkar: `%pip install pandas pyarrow numpy matplotlib scikit-learn xgboost ipykernel`.
''')
code('''
    from pathlib import Path
    import json
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from IPython.display import display
    from sklearn.metrics import average_precision_score, roc_auc_score
    from xgboost import XGBClassifier

    DATA = Path("datapakke_skredfare") / "data"
    TEMAROT = DATA / "vaer" / "temalag"
    TREFFMAAL = 0.70
    pd.set_option("display.max_columns", 20)

    grunnparametrar = [
        "rr_3h", "rr_6h", "rr_lag1d", "rr3d_lag1d", "rrl_lag1d",
        "rr3hprrr3hxm5_lag1d", "rrsc_lag1d", "sd_lag1d", "swepr_lag1d",
        "qtt_lag1d", "qtt7d_lag1d", "qttsdai_lag1d", "qtt3dls_lag1d",
        "gwb_landslideindex1_lag1d", "windSpeed10m24h06_lag1d",
        "fmi10d_lag1d", "fsm2_frd_lag1d", "gwb_qprqxyrx30yr_lag1d",
        "gwb_sssdev_lag1d", "tm_lag1d",
    ]
    valde_tema = [k.removesuffix("_lag1d") for k in grunnparametrar if k.endswith("_lag1d")]
    statar = ["mean", "p90", "max"]
    historikk_features = [f"{k}__{s}" for s in statar for k in grunnparametrar]
    perfekt_grunnlag = ["rr_neste24h_perfekt", "tm_neste24h_perfekt"]
    perfekt_features = [f"{k}__{s}" for s in statar for k in perfekt_grunnlag]
    featureoppsett = {
        "Historikk": historikk_features,
        "Historikk + perfekt vêr": historikk_features + perfekt_features,
    }
''')
md('''
    ## 2. Same historikk og fasit som i notebook 03

    Me brukar uendra kopling til førre døgn og same romlege oppsummering.
    Positive fylkesdøgn har minst éin positiv vegdag. Negative døgn er brukbare
    berre når alle vegdagane har brukbar fasit. Kvalitetsflagg og target
    inngår aldri i input eller i utvalet av vêrceller.
''')
# Keep the established baseline construction visible and identical.
baseline = source.cells[4].source
baseline = baseline.replace('def lag_fylkedogn(aar):', 'def lag_historikk(aar):')
baseline = baseline.replace(
    'return oppsummert.join(fasit, how="outer").sort_index()',
    'return (oppsummert.join(fasit, how="outer").sort_index(),\n'
    '            celler[["nve_celle", "pred_dato"]].copy())',
)
code(baseline)
md('''
    ## 3. Vêret gjennom døgnet me vil vurdere

    Eit modelldøgn startar **kl. 06 UTC**. For døgn D brukar me desse åtte
    3-timarsblokkene, med sluttid D kl. 09, 12, 15, 18, 21 og D+1 kl. 00, 03, 06.

    | Ny parameter | Utrekning per celle |
    |---|---|
    | `rr_neste24h_perfekt` | Sum av nedbøren i dei åtte blokkene, mm |
    | `tm_neste24h_perfekt` | Gjennomsnitt av dei åtte temperaturverdiane, °C |

    Dette dekkjer **D kl. 06 til D+1 kl. 06**, same periode som target.
    Ei blokk som sluttar kl. 06 på D høyrer til førre modelldøgn.
    Me les januar året etter for å få komplett vêr for 31. desember.
    Kvar parameter krev åtte gyldige blokker; ufullstendige celle-døgn får NaN.
    Me brukar desse verdiane som om dei var kjende kl. 06 på D.

    Ved ein ekte prognosetest må me erstatte dei med arkiverte prognosar
    utferda før varslingstidspunktet, og trene og evaluere med det grunnlaget.
''')
code('''
    def modell_dato(sluttid):
        # Første sluttid i modelldøgnet er kl. 09 UTC.
        return (sluttid - pd.Timedelta(hours=9)).dt.tz_convert(None).dt.normalize()

    def les_perfekt_vaer(aar, celle_dogn):
        fra = pd.Timestamp(f"{aar}-01-01 06:00", tz="UTC")
        til = pd.Timestamp(f"{aar + 1}-01-01 06:00", tz="UTC")
        celle_idar = celle_dogn.nve_celle.astype(int).unique().tolist()
        kolonnar = ["nve_celle", "valid_time", "rr_3h_mm", "temp_mean_3h_c"]
        maanader = [(aar, m) for m in range(1, 13)] + [(aar + 1, 1)]
        delar = []
        for y, m in maanader:
            fil = DATA / "vaer" / "tretimar" / f"year={y}" / f"month={m:02d}" / "data.parquet"
            if not fil.exists():
                raise FileNotFoundError(f"Manglar vêrfil: {fil}")
            delar.append(pd.read_parquet(fil, columns=kolonnar, filters=[
                ("nve_celle", "in", celle_idar),
                ("valid_time", ">", fra), ("valid_time", "<=", til),
            ]))
        vaer = pd.concat(delar, ignore_index=True)
        assert not vaer.duplicated(["nve_celle", "valid_time"]).any()
        assert vaer.valid_time.dt.hour.isin(range(0, 24, 3)).all()
        assert vaer.valid_time.eq(vaer.valid_time.dt.floor("3h")).all()
        vaer["pred_dato"] = modell_dato(vaer.valid_time)
        assert vaer.pred_dato.dt.year.eq(aar).all()
        # Sikrar eksakt same celleutval på kvar dato som i historikken.
        vaer = vaer.merge(celle_dogn, on=["nve_celle", "pred_dato"],
                          how="inner", validate="many_to_one")
        for kol in ["rr_3h_mm", "temp_mean_3h_c"]:
            vaer[kol] = vaer[kol].where(np.isfinite(vaer[kol]))
        grupper = vaer.groupby(["nve_celle", "pred_dato"])
        gyldige = grupper[["rr_3h_mm", "temp_mean_3h_c"]].count()
        assert grupper.size().le(8).all()
        nedboer = grupper.rr_3h_mm.sum(min_count=8).where(gyldige.rr_3h_mm.eq(8))
        temperatur = grupper.temp_mean_3h_c.mean().where(gyldige.temp_mean_3h_c.eq(8))
        verdiar = pd.DataFrame({"rr_neste24h_perfekt": nedboer,
                                "tm_neste24h_perfekt": temperatur}).reset_index()
        verdiar = celle_dogn.merge(verdiar, on=["nve_celle", "pred_dato"],
                                   how="left", validate="one_to_one")
        dagsgrupper = verdiar.groupby("pred_dato")[perfekt_grunnlag]
        oppsummert = pd.concat({"mean": dagsgrupper.mean(),
                                "p90": dagsgrupper.quantile(0.90),
                                "max": dagsgrupper.max()}, axis=1)
        oppsummert.columns = [f"{k}__{s}" for s, k in oppsummert.columns]
        dekning = verdiar.groupby("pred_dato")[perfekt_grunnlag].count().div(
            celle_dogn.groupby("pred_dato").size(), axis=0)
        dekning.columns = [f"{k}__dekning" for k in dekning.columns]
        return oppsummert.join(dekning)

    # Kontroll av grensa kl. 06 og årsskiftet.
    kontrolltider = pd.Series(pd.to_datetime([
        "2025-01-01 06:00Z", "2025-01-01 09:00Z", "2025-01-02 06:00Z",
    ]))
    assert modell_dato(kontrolltider).tolist() == list(pd.to_datetime([
        "2024-12-31", "2025-01-01", "2025-01-01",
    ]))
''')
md('''
    ## 4. Bygg tabellen år for år

    Første køyring kan ta nokre minutt. Framdrifta viser eitt år om gongen.
    Me fyller ikkje manglar med framtidige verdiar og fjernar ingen døgn på
    grunn av dei nye featurane. XGBoost handterer NaN.
''')
code('''
    aarstabellar = []
    for aar in range(2015, 2026):
        historikk, celle_dogn = lag_historikk(aar)
        perfekt = les_perfekt_vaer(aar, celle_dogn)
        aarstabellar.append(historikk.join(perfekt, validate="one_to_one"))
        print(f"{aar}: {len(historikk)} døgn ferdige.", flush=True)
    fylkedogn = pd.concat(aarstabellar).sort_index()
    assert fylkedogn.index.is_unique
    assert len(historikk_features) == 60 and len(perfekt_features) == 6
    assert not {"har_episode", "brukbar_fasit", "positive_vegar"}.intersection(
        featureoppsett["Historikk + perfekt vêr"])
    display(fylkedogn[perfekt_features + ["har_episode"]].head())
    dekning_kol = [f"{k}__dekning" for k in perfekt_grunnlag]
    display(fylkedogn[dekning_kol].groupby(fylkedogn.index.year).agg(["min", "mean"]).round(4))
''')
md('''
    ## 5. Dei same trenings-, validerings- og testdøgna

    2015–2023 lærer modellen, 2024 vel terskelen, og 2025 viser den historiske
    samanlikninga. Treff og feil brukar berre døgn med brukbar fasit.
    Me viser også kor mange av **alle** testdøgna me ville ha merkt.
''')
code(source.cells[8].source.split('X_train, y_train =')[0] + '''
display(pd.DataFrame({
    "Historikk: manglar_%": train[historikk_features].isna().mean().mul(100),
}).dropna().round(2).head())
display(pd.DataFrame({
    namn: data[perfekt_features].isna().mean().mul(100)
    for namn, data in [("Trening", train), ("Validering", valid), ("Test", test)]
}).round(2))
'''.replace('TESTAAR', '2025'))
# The reused split cell refers to TESTAAR in its original body.
nb.cells[-1].source = 'TESTAAR = 2025\n' + nb.cells[-1].source
md('''
    ## 6. Treffmål og arbeidsmengd

    Me vel høgaste skårterskel som fangar minst 70 % av positive fylkesdøgn
    i 2024. Det gir færrast merkte døgn ved ein felles terskel.
    Like skårar kjem med samla. AP og ROC-AUC er støttemål.
''')
code(source.cells[10].source)
md('''
    ## 7. Tren to modellar med same innstillingar

    Me brukar innstillingane som treningsfoldane i notebook 03 valde:
    200 tre, djupn 1 og `min_child_weight=1`.
    Dei er uendra her, slik at me først undersøker effekten av nye input.
    Dette er ikkje eit nytt parametersøk eller ei vurdering av beste moglege modell.
''')
code('''
    faste_param = dict(
        objective="binary:logistic", tree_method="hist", learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
        random_state=42, n_jobs=4, max_depth=1, min_child_weight=1, n_estimators=200,
    )
    modellar = {}
    for namn, features in featureoppsett.items():
        modell = XGBClassifier(**faste_param)
        modell.fit(train[features], train.har_episode.astype(int))
        modellar[namn] = modell
        print(f"{namn}: trent med {len(features)} features og {len(train)} døgn.")
''')
md('''
    ## 8. Vel éin terskel per modell på 2024

    Skårane endrar skala når input endrar seg. Me vel derfor ein eigen terskel
    for kvar modell ved det same treffmålet. Begge brukar dei same 46 positive
    fylkesdøgna i valideringa; 33 treff er nødvendig for å nå minst 70 %.
''')
code('''
    tersklar = {}
    valid_resultat = []
    for namn, modell in modellar.items():
        skaar = modell.predict_proba(valid[featureoppsett[namn]])[:, 1]
        tersklar[namn] = terskel_ved_treff(valid.har_episode, skaar)
        valid_resultat.append({"modell": namn, "terskel": tersklar[namn],
                               **maal_resultat(valid.har_episode, skaar, tersklar[namn])})
    valid_resultat = pd.DataFrame(valid_resultat).set_index("modell")
    display(valid_resultat.round(4))
    assert valid_resultat["treff_%"].ge(100 * TREFFMAAL).all()
''')
md('''
    ## 9. Samanlikn på 2025 med låste tersklar

    Les treffgrad saman med talet merkte døgn. To tersklar med same mål på
    2024 gir ikkje nødvendigvis same treffgrad i 2025.
    Me endrar ikkje tersklane for å tvinge modellane til 70 % på 2025.
    Samanlikninga viser heile modelloppsett, ikkje ein årsakseffekt av vêret.
''')
code('''
    test_resultat = []
    arbeidsmengd = []
    fylke_2025 = test_alle[["har_episode", "brukbar_fasit", "positive_vegar"]].copy()
    kjende = test_alle.brukbar_fasit.to_numpy(dtype=bool)
    for namn, modell in modellar.items():
        skaar = modell.predict_proba(test_alle[featureoppsett[namn]])[:, 1]
        merka = skaar >= tersklar[namn]
        fylke_2025[f"skaar: {namn}"] = skaar
        fylke_2025[f"merka: {namn}"] = merka
        test_resultat.append({"modell": namn, "terskel_fraa_2024": tersklar[namn],
                              **maal_resultat(test.har_episode, skaar[kjende], tersklar[namn])})
        arbeidsmengd.append({"modell": namn, "alle_dogn": len(test_alle),
                             "merkte_dogn": int(merka.sum()), "merkte_dogn_%": 100 * merka.mean(),
                             "usikre_negative_dogn": int((~kjende).sum())})
    test_resultat = pd.DataFrame(test_resultat).set_index("modell")
    arbeidsmengd = pd.DataFrame(arbeidsmengd).set_index("modell")
    display(test_resultat.round(4))
    display(arbeidsmengd.round(2))

    # Berre to små tabellar; overskriv ikkje den opphavlege fylkesmodellen.
    samanlikning = pd.concat({"Validering 2024": valid_resultat,
                              "Historisk test 2025": test_resultat})
    display(samanlikning[["merkte_dogn_%", "treff_%", "fanga_positive", "oversette_positive"]].round(2))
''')
md('''
    ## 10. Kva døgn endrar prioritering?

    Dei to modellane har ulike skårskalaer, så me viser avgjerdene ved kvar
    sin låste terskel. Svarte strekar viser positive fylkesdøgn i utvalet.
    Ei manglande registrering stadfestar ikkje at ingen skred skjedde.
''')
code('''
    fig, axes = plt.subplots(2, 1, figsize=(13, 4.5), sharex=True)
    for ax, namn in zip(axes, modellar):
        ax.bar(fylke_2025.index, fylke_2025[f"merka: {namn}"].astype(int),
               width=1, color="#df8c43", label="Merkt fylke")
        ax.vlines(fylke_2025.index[fylke_2025.har_episode], 0, 1,
                  color="#173344", linewidth=1, label="Rapportert positivt fylkesdøgn")
        ax.set(title=namn, yticks=[], ylim=(0, 1.1))
    axes[0].legend(loc="upper right")
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m"))
    axes[-1].set_xlabel("Modelldøgn i 2025, frå kl. 06 UTC")
    fig.suptitle("Historisk eksperiment: observert framtidig vêr som perfekt prognose")
    plt.tight_layout()
    plt.show()

    berre_perfekt = (fylke_2025["merka: Historikk + perfekt vêr"]
                     & ~fylke_2025["merka: Historikk"])
    berre_historikk = (fylke_2025["merka: Historikk"]
                       & ~fylke_2025["merka: Historikk + perfekt vêr"])
    display(pd.DataFrame({
        "dogn": [int(berre_perfekt.sum()), int(berre_historikk.sum())],
        "positive_dogn": [int(fylke_2025.loc[berre_perfekt, "har_episode"].sum()),
                            int(fylke_2025.loc[berre_historikk, "har_episode"].sum())],
    }, index=["Berre perfekt-vêr-modellen merkar", "Berre historikkmodellen merkar"]))
''')
md('''
    ## Kva har me lært?

    - Korleis endrar merkte døgn og treffgrad seg ved tersklane frå 2024?
    - Fangar den nye modellen andre positive fylkesdøgn?
    - Er dekninga av dei nye vêrparametrane god gjennom heile perioden?

    Dette eksperimentet legg medvite inn informasjon frå etter varslingstidspunktet.
    Det er nyttig for å undersøkje framtidig vêr som input, men ein målt gevinst
    kan bli mindre eller forsvinne med ekte prognosefeil. Historiske analysar kan
    også vere reviderte. Dei opphavlege modellane og HTML-kartet er uendra.

    Neste steg er arkiverte prognosar som faktisk var tilgjengelege då varselet
    skulle ha vore sendt. Eit nytt parametersøk og ny evaluering høyrer til det steget.
''')
nbf.validate(nb)
target = ROOT / '04_perfekt_vaerprognose_fylke.ipynb'
nbf.write(nb, target)
print(f'Laga {target.name} med {sum(c.cell_type == "code" for c in nb.cells)} kodeceller.')
