"""Create the road-segment experiment, using the established baseline code."""
from pathlib import Path
from textwrap import dedent
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
source = nbf.read(ROOT / '02_baseline_regresjon.ipynb', as_version=4)
county = nbf.read(ROOT / '04_perfekt_vaerprognose_fylke.ipynb', as_version=4)
nb = nbf.v4.new_notebook(metadata=source.metadata)


def md(s): nb.cells.append(nbf.v4.new_markdown_cell(dedent(s).strip()))
def code(s): nb.cells.append(nbf.v4.new_code_cell(dedent(s).strip()))


md('''
    # Vegstrekningar med observert vêr som «perfekt prognose»

    Dette er hovudeksperimentet: Kan me fange fleire positive vegdagar med
    mindre vegandel når modellen også får vêret i sjølve skreddøgnet?

    | Modell | Input |
    |---|---|
    | Historikk | Dei 22 historikkfeaturane frå notebook 02 |
    | Historikk + perfekt vêr | Dei 22 + nedbørssum og middeltemperatur neste 24 timar |
    | Historikk + perfekt vêr, tuna | Same 24 features, med nye hyperparameterar frå tidsfoldar |

    Me brukar **observert framtidig vêr som om det var ein perfekt prognose**.
    Dette er medvite framtidsinformasjon. Det er eit historisk eksperiment,
    ikkje dokumentasjon av operativ varsling eller ekte prognosekvalitet.
    Ein eventuell gevinst kan bli mindre eller forsvinne med prognosefeil.

    Alle modellane brukar same rader og trening 2015–2023. Dei to første
    held dei gamle innstillingane. Den tredje vel nye hyperparameterar berre
    frå treningsfoldane. Kvar modell får sin eigen terskel frå 2024 med mål om minst
    70 % treff og minst mogleg vegandel. Tersklane er låste i samanlikninga på 2025.
    2025 er brukt til utforsking og er ikkje ein urørt test.

    Køyr cellene ovanfrå og ned med `.venv` som kernel frå prosjektmappa.
''')
md('''
    ## 1. Oppsett og dei 22 opphavlege featurane

    Éi rad er ei vegstrekning gjennom eitt døgn frå kl. 06 UTC.
    `kandidat` betyr minst éi rapportert lausmasseskredepisode i dette døgnet.
    Me brukar same kvalitetsfilter som i notebook 02.

    Ved manglande pakkar: `%pip install pandas pyarrow numpy matplotlib scikit-learn xgboost ipykernel`.
''')
code('''
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.ticker import MaxNLocator
    from IPython.display import display
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import ParameterGrid
    from xgboost import XGBClassifier

    DATA = Path("datapakke_skredfare") / "data"
    TEMAROT = DATA / "vaer" / "temalag"
    TREFFMAAL = 0.70
    pd.set_option("display.max_columns", 20)
''')
code(source.cells[4].source.split('\nhistorikk_features =')[0] + '''
historikk_features = features.copy()
perfekt_features = ["rr_neste24h_perfekt", "tm_neste24h_perfekt"]
featureoppsett = {
    "Historikk": historikk_features,
    "Historikk + perfekt vêr": historikk_features + perfekt_features,
}
''')
md('''
    ## 2. Same innlesing og historikk som før

    `_lag1d` koplar inn tidsstempelet eitt døgn før starten. Denne koplinga
    er uendra. Nye framtidsfeatures får eigne namn med `_perfekt`.
    Tid, veg-ID, target og kvalitetsflagg blir ikkje input til modellen.
''')
code(source.cells[6].source.split('datodeling =')[0] + '\n\n' +
     source.cells[8].source.split('train = legg_til_temalag')[0])
md('''
    ## 3. To nye features for sjølve modelldøgnet

    Me reknar vêr per celle over **D kl. 06 til D+1 kl. 06 UTC**.
    3-timarsdataa har sluttstempel. Dei åtte blokkene sluttar D kl. 09, 12,
    15, 18, 21 og D+1 kl. 00, 03, 06.

    | Feature | Innhald |
    |---|---|
    | `rr_neste24h_perfekt` | Nedbørssummen i dei åtte blokkene, mm |
    | `tm_neste24h_perfekt` | Gjennomsnittleg temperatur i dei åtte blokkene, °C |

    Alle strekningar med same vêrcelle og dato får same to verdiar.
    Kvar parameter krev åtte gyldige blokker. Ved hol får han NaN.
    Me les januar året etter for å fullføre 31. desember.
    Me brukar verken target eller skredtidspunktet til å velje vêrvindauge.

    Dette er det samla vêret gjennom targetdøgnet, også vêret etter at eit
    eventuelt skred skjedde. Ein ekte prognosetest krev prognosar utferda
    før kl. 06 på D, ikkje observerte verdiar frå etter dette tidspunktet.
''')
weather = next(c.source for c in county.cells if c.cell_type == 'code' and 'def modell_dato' in c.source)
weather = weather.replace('def les_perfekt_vaer(aar, celle_dogn):', 'def les_perfekt_vaer_celler(aar, celle_dogn):')
start = weather.index('    dagsgrupper =')
end = weather.index('\n# Kontroll av grensa')
weather = weather[:start] + '    return verdiar\n' + weather[end:]
code(weather)
md('''
    ## 4. Bygg vegdagane år for år

    Innlesinga, parametersøket og modelltreninga tek nokre minutt og krev
    fleire GB ledig minne. Framdrifta viser kvart år og kvar foldkøyring.
    Ingen rader blir fjerna på grunn av dei nye featurane. Alle modellane
    brukar nøyaktig same vegdagar i samanlikninga.
''')
code('''
    datodeling = pd.read_csv(DATA / "modellgrunnlag" / "datodeling.csv").set_index("periode")
    periodar = {
        "Trening": (pd.Timestamp(datodeling.loc["trening", "fra"]),
                     pd.Timestamp(datodeling.loc["trening", "til"])),
        "Validering": (pd.Timestamp(datodeling.loc["validering", "fra"]),
                         pd.Timestamp(datodeling.loc["validering", "til"])),
        "Test 2025": (max(pd.Timestamp("2025-01-01"), pd.Timestamp(datodeling.loc["test", "fra"])),
                       min(pd.Timestamp("2025-12-31"), pd.Timestamp(datodeling.loc["test", "til"]))),
    }
    aarsdata = []
    for aar in range(2015, 2026):
        veg = les_vegdagar(aar, pd.Timestamp(f"{aar}-01-01"), pd.Timestamp(f"{aar}-12-31"))
        veg = legg_til_temalag(veg)
        celle_dogn = veg[["nve_celle", "pred_dato"]].drop_duplicates().copy()
        perfekt = les_perfekt_vaer_celler(aar, celle_dogn)
        veg = veg.merge(perfekt, on=["nve_celle", "pred_dato"], how="left", validate="many_to_one")
        kolonnar = ["strekning_id", "nve_celle", "pred_dato", "overflate_m", "kandidat"]
        aarsdata.append(veg[kolonnar + featureoppsett["Historikk + perfekt vêr"]])
        print(f"{aar}: {len(veg):,} vegdagar ferdige.", flush=True)
    vegdagar = pd.concat(aarsdata, ignore_index=True)
    del aarsdata
    assert not vegdagar.duplicated(["strekning_id", "pred_dato"]).any()
    assert len(historikk_features) == 22 and len(featureoppsett["Historikk + perfekt vêr"]) == 24
    utval = {namn: vegdagar.loc[vegdagar.pred_dato.between(fra, til)].reset_index(drop=True)
             for namn, (fra, til) in periodar.items()}
    train, valid, test = [utval[k] for k in ["Trening", "Validering", "Test 2025"]]
    del vegdagar
    assert train.pred_dato.max() < valid.pred_dato.min() < test.pred_dato.min()
    display(pd.DataFrame({namn: {
        "vegdagar": len(d), "positive_vegdagar": int(d.kandidat.sum()),
        "fra": d.pred_dato.min(), "til": d.pred_dato.max(),
    } for namn, d in utval.items()}).T)
    display(pd.DataFrame({namn: d[perfekt_features].isna().mean().mul(100)
                          for namn, d in utval.items()}).round(3))
    display(train[["pred_dato", "strekning_id"] + perfekt_features].head())
''')
md('''
    ## 5. Vegandel og treffgrad

    Me minimerer delen **km-døgn** ved minst 70 % treff på positive vegdagar
    i 2024. Lange strekningar tel meir i arbeidsmengda. Treffgraden tel
    positive vegdagar uavhengig av lengd, og like skårar kjem med samla.
    Fleire episodar på same vegdag tel framleis som éi positiv rad.
''')
code(source.cells[28].source.split('vegkurver =')[0] + '''
def maal_resultat(data, skaar, terskel):
    skaar = np.asarray(skaar)
    assert len(data) == len(skaar) and np.isfinite(skaar).all()
    merka = skaar >= terskel
    y = data.kandidat.to_numpy(dtype=bool)
    lengd = data.overflate_m.astype(float)
    dagleg_total = lengd.groupby(data.pred_dato).sum()
    dagleg_merka = lengd.where(merka, 0).groupby(data.pred_dato).sum()
    dagleg_andel = dagleg_merka / dagleg_total
    fanga = int((merka & y).sum())
    return {
        "vegdagar": len(data), "positive_vegdagar": int(y.sum()),
        "fanga_positive": fanga, "oversette_positive": int(y.sum()) - fanga,
        "treff_%": 100 * fanga / y.sum(),
        "vegandel_%": 100 * lengd[merka].sum() / lengd.sum(),
        "km_per_doegn": dagleg_merka.mean() / 1000,
        "dagleg_p95_%": 100 * dagleg_andel.quantile(0.95),
        "dagleg_maks_%": 100 * dagleg_andel.max(),
        "AP": average_precision_score(y, skaar), "ROC_AUC": roc_auc_score(y, skaar),
    }
''')
md('''
    ## 6. Tren dei to referansemodellane

    Me held fast på vinnaren frå treningsfoldane i notebook 02:
    200 tre, djupn 2 og `min_child_weight=5`.
    Begge lærer på heile 2015–2023. Desse held same innstillingar som før,
    slik at me kan sjå effekten av nye input og av tuninga kvar for seg.
''')
code('''
    faste_param = dict(
        objective="binary:logistic", tree_method="hist", learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
        random_state=42, n_jobs=4, max_depth=2, min_child_weight=5, n_estimators=200,
    )
    modellar = {}
    for namn, modellfeatures in featureoppsett.items():
        modell = XGBClassifier(**faste_param)
        modell.fit(train[modellfeatures], train.kandidat.astype(int))
        modellar[namn] = modell
        print(f"{namn}: ferdig, {len(modellfeatures)} features.", flush=True)
''')
md('''
    ## 7. Tidsfoldar og hyperparameterar for modellen med perfekt vêr

    Me prøver åtte oppsett på dei **24 featurane**, med same tidsfoldar som
    i notebook 02. Alle vegstrekningar på same dato får same rolle.

    | Fold | Trening frå 2015 fram til | Kontrollperiode |
    |---|---|---|
    | 1 | 2017, med 14 døgn avstand | 2018–2019 |
    | 2 | 2019, med 14 døgn avstand | 2020–2021 |
    | 3 | 2021, med 14 døgn avstand | 2022–2023 |

    Me varierer `max_depth` mellom 2 og 3, `min_child_weight` mellom 1 og 5,
    og `n_estimators` mellom 200 og 400. Det førre oppsettet er med i søket.
    Åtte oppsett og tre foldar gir **24 modelltilpassingar**.

    Kvart oppsett får ein foldterskel ved minst 70 % treff. Me vel oppsettet
    med **lågast gjennomsnittleg vegandel over dei tre kontrollperiodane**,
    med lik vekt per fold. Ved likt snitt føretrekkjer me færre tre og lågare djupn.
    Me viser også standardavvik og verste fold. XGBoost lærer framleis med
    logloss; vegandel ved treffkravet er målet som vel hyperparameterane.

    Verken 2024 eller 2025 blir brukte i dette søket. Foldtersklane blir ikkje
    overførte til den endelege modellen.
''')
code('''
    sok_features = featureoppsett["Historikk + perfekt vêr"]
    X_sok, y_sok = train[sok_features], train.kandidat.astype(int)
    datoar = train.pred_dato
    foldar, foldoversikt = [], []
    for nr, (fra_aar, til_aar) in enumerate([(2018, 2019), (2020, 2021), (2022, 2023)], 1):
        fra, til = pd.Timestamp(f"{fra_aar}-01-01"), pd.Timestamp(f"{til_aar}-12-31")
        i_train = np.flatnonzero(datoar < fra - pd.Timedelta(days=14))
        i_kontroll = np.flatnonzero(datoar.between(fra, til))
        assert len(i_train) and len(i_kontroll)
        assert y_sok.iloc[i_train].nunique() == 2 and y_sok.iloc[i_kontroll].sum() > 0
        assert datoar.iloc[i_train].max() < fra - pd.Timedelta(days=14)
        foldar.append((i_train, i_kontroll))
        foldoversikt.append({"fold": nr, "trening_til": datoar.iloc[i_train].max(),
                             "kontroll_fra": datoar.iloc[i_kontroll].min(),
                             "kontroll_til": datoar.iloc[i_kontroll].max(),
                             "treningsrader": len(i_train), "kontrollrader": len(i_kontroll),
                             "positive_i_kontroll": int(y_sok.iloc[i_kontroll].sum())})
    display(pd.DataFrame(foldoversikt).set_index("fold"))
    param_grid = {"max_depth": [2, 3], "min_child_weight": [1, 5], "n_estimators": [200, 400]}
    kandidatar = list(ParameterGrid(param_grid))
    display(pd.DataFrame(kandidatar))
''')
code('''
    foldresultat = []
    for nr, params in enumerate(kandidatar, 1):
        for foldnr, (i_train, i_kontroll) in enumerate(foldar, 1):
            modell = XGBClassifier(**{**faste_param, **params})
            modell.fit(X_sok.iloc[i_train], y_sok.iloc[i_train])
            skaar = modell.predict_proba(X_sok.iloc[i_kontroll])[:, 1]
            kurve = prioriteringskurve(train.iloc[i_kontroll], skaar)
            val = kurve.loc[kurve.recall.ge(TREFFMAAL)].iloc[0]
            foldresultat.append({**params, "fold": foldnr, "terskel_i_fold": val.terskel,
                                 "vegandel": val.vegandel, "treffgrad": val.recall})
            print(f"Oppsett {nr}/{len(kandidatar)}, fold {foldnr}/3: "
                  f"vegandel {val.vegandel:.2%}, treff {val.recall:.2%}", flush=True)
    foldresultat = pd.DataFrame(foldresultat)
    resultat_cv = foldresultat.groupby(list(param_grid), as_index=False).agg(
        vegandel_snitt=("vegandel", "mean"), vegandel_std=("vegandel", "std"),
        vegandel_verst=("vegandel", "max"), treff_snitt=("treffgrad", "mean"),
    ).sort_values(["vegandel_snitt", "n_estimators", "max_depth", "min_child_weight"]).reset_index(drop=True)
    beste_param = {k: int(resultat_cv.loc[0, k]) for k in param_grid}
    visning = resultat_cv.copy()
    for k in ["vegandel_snitt", "vegandel_std", "vegandel_verst", "treff_snitt"]:
        visning[k + "_%"] = 100 * visning.pop(k)
    display(visning.round(2))
    print("Valde parameterar frå treningsfoldane:", beste_param)

    TUNA_NAMN = "Historikk + perfekt vêr, tuna"
    featureoppsett[TUNA_NAMN] = sok_features.copy()
    tuna = XGBClassifier(**{**faste_param, **beste_param})
    tuna.fit(X_sok, y_sok)
    modellar[TUNA_NAMN] = tuna
    print("Vinnaren er trent på heile 2015–2023.", flush=True)
''')
md('''
    ## 8. Vel tersklane på 2024

    Kvar modell får sin eigen terskel ved same treffkrav. Me skal fange
    minst 59 av dei 83 positive vegdagane for å nå 70 %.
    Skårane kan endre skala med nye input, så me overfører ikkje den gamle
    terskelen til den nye modellen.
''')
code('''
    tersklar, valid_skaar = {}, {}
    valid_resultat = []
    for namn, modell in modellar.items():
        skaar = modell.predict_proba(valid[featureoppsett[namn]])[:, 1]
        valid_skaar[namn] = skaar
        kurve = prioriteringskurve(valid, skaar)
        tersklar[namn] = float(kurve.loc[kurve.recall.ge(TREFFMAAL)].iloc[0].terskel)
        valid_resultat.append({"modell": namn, "terskel": tersklar[namn],
                               **maal_resultat(valid, skaar, tersklar[namn])})
    valid_resultat = pd.DataFrame(valid_resultat).set_index("modell")
    display(valid_resultat.round(5))
    assert valid_resultat["treff_%"].ge(100 * TREFFMAAL).all()
''')
md('''
    ## 9. Historisk samanlikning på 2025 med låste tersklar

    Les vegandel saman med faktisk treffgrad. Same 70 %-mål på 2024 gir
    ikkje nødvendigvis same treffgrad på 2025. Me vel ingen terskel med
    fasiten frå 2025. Tala gjeld vegdagane med brukbar fasit i begge oppsett.
''')
code('''
    test_skaar, test_resultat = {}, []
    dagleg_2025 = pd.DataFrame(index=pd.DatetimeIndex(sorted(test.pred_dato.unique())))
    total_m = test.groupby("pred_dato").overflate_m.sum()
    for namn, modell in modellar.items():
        skaar = modell.predict_proba(test[featureoppsett[namn]])[:, 1]
        test_skaar[namn] = skaar
        test_resultat.append({"modell": namn, "terskel_fraa_2024": tersklar[namn],
                              **maal_resultat(test, skaar, tersklar[namn])})
        merka = skaar >= tersklar[namn]
        merka_m = test.overflate_m.where(merka, 0).groupby(test.pred_dato).sum()
        dagleg_2025[namn] = merka_m / total_m
    test_resultat = pd.DataFrame(test_resultat).set_index("modell")
    display(test_resultat.round(5))
    samanlikning = pd.concat({"Validering 2024": valid_resultat,
                              "Historisk test 2025": test_resultat})
    display(samanlikning[["vegandel_%", "treff_%", "fanga_positive", "oversette_positive",
                          "km_per_doegn", "dagleg_p95_%"]].round(2))
''')
md('''
    ## 10. Dagleg vegandel og rapporterte skredepisodar

    Linjene viser dagleg prioritert vegandel ved kvar modell sin låste terskel,
    på venstre akse. Søylene viser **talet rapporterte skredepisodar per døgn**,
    på høgre akse. Episodane er kopla til dei same evaluerbare vegdagane som
    linjene, med `ny_strekning_id` og `pred_dato` frå episodelista.
    Fleire episodar på same vegdag kan telje fleire i søylene, men tel berre
    éin positiv vegdag i treffmålet. Fråvær av registrering stadfestar ikkje skredtryggleik.
    Dersom søket vel same oppsett som før, ligg dei to perfekt-vêr-linjene
    oppå kvarandre.

    Tabellen under viser kva positive vegdagar dei tre modellane fangar.
''')
code('''
    episodar = pd.read_csv(DATA / "hendingar" / "episodar_med_ny_strekning.csv",
                           usecols=["episode_id", "ny_strekning_id", "pred_dato"],
                           parse_dates=["pred_dato"])
    episodar = episodar.rename(columns={"ny_strekning_id": "strekning_id"})
    episodar = episodar.merge(test[["strekning_id", "pred_dato", "kandidat"]],
                              on=["strekning_id", "pred_dato"], how="inner", validate="many_to_one")
    assert episodar.episode_id.is_unique and episodar.kandidat.all()
    hendingar_per_dogn = episodar.groupby("pred_dato").episode_id.nunique().reindex(
        dagleg_2025.index, fill_value=0)
    assert set(map(tuple, episodar[["strekning_id", "pred_dato"]].to_numpy())) == set(
        map(tuple, test.loc[test.kandidat, ["strekning_id", "pred_dato"]].to_numpy()))

    ax = dagleg_2025.mul(100).plot(figsize=(13, 5), linewidth=1.1,
                                  color=["#2875b2", "#df8c43", "#21845c"])
    ax.set(ylabel="Prioriterte km-døgn (%)", xlabel="Modelldøgn i 2025",
           title="Historisk eksperiment med observert framtidig vêr")
    ax.set_ylim(bottom=0)
    ax_hendingar = ax.twinx()
    ax_hendingar.bar(hendingar_per_dogn.index, hendingar_per_dogn, width=0.85,
                     color="#73588c", alpha=0.38, label="Rapporterte skredepisodar")
    ax_hendingar.set_ylabel("Rapporterte skredepisodar (tal)", color="#65487b")
    ax_hendingar.tick_params(axis="y", colors="#65487b")
    ax_hendingar.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax_hendingar.set_ylim(0, max(1, int(hendingar_per_dogn.max())) * 1.25)
    # Teikn modellinjene framfor søylene utan å dekkje dei med bakgrunnsfargen.
    ax.set_zorder(ax_hendingar.get_zorder() + 1)
    ax.patch.set_visible(False)
    linjer, namn = ax.get_legend_handles_labels()
    soyler, soyle_namn = ax_hendingar.get_legend_handles_labels()
    ax.legend(linjer + soyler, namn + soyle_namn, loc="upper right", ncol=2, fontsize=9)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m"))
    plt.tight_layout()
    plt.show()

    historikk_merka = test_skaar["Historikk"] >= tersklar["Historikk"]
    perfekt_merka = test_skaar["Historikk + perfekt vêr"] >= tersklar["Historikk + perfekt vêr"]
    positive = test.loc[test.kandidat, ["pred_dato", "strekning_id"]].copy()
    positive["Historikk fangar"] = historikk_merka[test.kandidat.to_numpy(dtype=bool)]
    positive["Perfekt vêr fangar"] = perfekt_merka[test.kandidat.to_numpy(dtype=bool)]
    positive["Tuna perfekt vêr fangar"] = (test_skaar[TUNA_NAMN] >= tersklar[TUNA_NAMN])[
        test.kandidat.to_numpy(dtype=bool)]
    display(positive.groupby(["Historikk fangar", "Perfekt vêr fangar", "Tuna perfekt vêr fangar"]
                              ).size().rename("positive_vegdagar"))
''')
md('''
    ## Kva betyr resultatet?

    - På 2024 samanliknar me vegandel ved same treffkrav.
    - På 2025 samanliknar me både vegandel og treff med låste tersklar.
    - Ulik treffgrad på 2025 betyr at me må lese begge måla saman.
    - Hyperparameterane kjem frå 2015–2023, og tersklane frå 2024.

    Vêret i heile targetdøgnet er medvite kjent på førehand i dette forsøket.
    Dette gir inga måling av effekten av faktiske prognosefeil, og ingen
    garantert øvre grense for prestasjonen til ein annan modell.
    Fasiten er vegtilknytte registreringar, historiske analysar kan vere reviderte,
    og 2025 er ikkje ein urørt test.

    Dei opphavlege modellane og HTML-kartet er uendra. Neste steg kan vere
    intensitet i nedbøren og arkiverte, ekte vêrprognosar.
''')
nbf.validate(nb)
target = ROOT / '05_perfekt_vaerprognose_veg.ipynb'
nbf.write(nb, target)
print(f'Laga {target.name} med {sum(c.cell_type == "code" for c in nb.cells)} kodeceller.')
