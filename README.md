# Cas Kaggle APC 2026 

Cas Kaggle de l'assignatura d'Aprenentatge Computacional (UAB), fet per Ty Devia Ballesteros (NIU 1707442).

## Pregunta
Amb només la informació disponible abans de la primera jugada (ratings dels dos jugadors, control de temps i si la partida és puntuable), quina probabilitat hi ha que guanyin les blanques?

## Base de dades
- Chess Game Dataset (Lichess), Kaggle: https://www.kaggle.com/datasets/datasnaek/chess
- Fitxer games.csv: 20.058 partides × 16 columnes (2013–2017), una fila per partida.
- Després de treure els ids repetits queden 19.113 partides, i 18.225 un cop descartats els empats (P(blanques guanyen) = 0,524).
- Variables que s'usen (totes conegudes abans de començar): white_rating, black_rating, rating_diff, rating_mean, base_min, inc, speed, rated.
- Variables excloses per data leakage: turns, victory_status, moves, last_move_at i opening_* (només es coneixen durant o després de la partida). Amb només victory_status + paritat de turns s'obtindria ROC-AUC = 0,94, contra 0,72 amb rating_diff: aquesta diferència és la prova de la fuita (secció 1.9 de exploration.ipynb).

## Com executar-ho

un cop per evitar mirar el test mes de un cop.
Primer, executar src\chess_utils.py. Després, executar exploration.ipynb; tots dos processos triguen només uns segons. Finalment, executar models.ipynb, que triga aproximadament entre 10 i 12 minuts.

**Important:** La secció 5 de models.ipynb només es pot executar una vegada, per evitar consultar el conjunt de test més d'un cop.

## Mètode en resum

1. **Neteja determinista:** s'eliminen ids repetits i es descarten els empats.
2. **Split 80/20 per jugador** (GroupShuffleSplit, grup = white_id): 14.502 partides de train i 3.723 de test. S'agrupa per white_id perquè el graf de jugadors té un component connex gegant (89,2 % de les partides) i no permet un split sense jugadors comuns.
3. **Tot el que s'aprèn** (imputació, escalat, codificació) va dins d'un Pipeline i només s'ajusta amb train.
4. **Validació creuada** StratifiedGroupKFold de 5 folds sobre train, la mateixa per a tots els models.
5. **Mètrica principal: ROC-AUC**, perquè el target és gairebé equilibrat, no depèn del llindar i el resultat natural és una probabilitat. Complementàries: balanced accuracy, log-loss, Brier i calibratge. El F1 de la classe "blanques" no serveix per triar, perquè el Dummy el supera.
6. **Models:** Dummy i LogReg només amb rating_diff (baselines), KNN, regressió logística, SVM, Random Forest i HistGradientBoosting, cadascun amb cerca d'hiperparàmetres (GridSearch o RandomizedSearch).
7. **Regla de selecció fixada abans de mirar el test:** el millor AUC de CV i, entre els que queden dins d'1 sd, el més simple.

## Resultats principals

**Comparativa en validació creuada (train, 5 folds per grups):**

| Model | Millor configuració | ROC-AUC (CV) | Accuracy (CV) |
|---|---|---|---|
| Dummy (classe majoritària) | – | 0,500 | 0,525 |
| LogReg només rating_diff (baseline) | – | 0,721 ± 0,013 | 0,652 |
| LogReg (model final) | L1, C = 0,01 | 0,721 ± 0,013 | 0,654 |
| SVM | RBF, C = 6,54, γ = 0,001 | 0,720 ± 0,013 | 0,655 |
| HistGradientBoosting | lr = 0,05, depth = 2, iter = 100, leaf = 60 | 0,720 ± 0,014 | 0,649 |
| Random Forest | depth = 5, leaf = 1, 300 arbres | 0,719 ± 0,013 | 0,653 |
| KNN | k = 101, euclidiana, uniforme | 0,711 ± 0,013 | 0,646 |

**Model final:** regressió logística (L1, C = 0,01). La regularització deixa 5 de 7 coeficients a zero, de manera que el model és de fet una logística d'una sola variable, rating_diff, equivalent a un model d'Elo.

**Resultat al test (una sola lectura):**

| | ROC-AUC | Accuracy | Balanced acc. | Log-loss | Brier |
|---|---|---|---|---|---|
| Model final | 0,703 (IC95 % [0,683, 0,725]) | 0,642 | 0,641 | 0,628 | 0,219 |
| Baseline rating_diff | 0,703 | 0,644 | 0,642 | 0,629 | 0,219 |
| Dummy | 0,500 | 0,520 | 0,500 | 0,692 | 0,250 |

**Conclusions:**

- **Tot el senyal ve de rating_diff.** El seu AUC cru (sense ajustar res) ja és 0,721. Cinc models de complexitat molt diferent empaten, i el bootstrap per grups deixa HistGB, RF i KNN per sota del baseline.
- **El sostre és d'informació, no de model.** Les corbes d'aprenentatge són planes (més dades no ajuden), les de validació només mostren variança en pujar la complexitat, i el Nested CV descarta que la cerca inflés els resultats (< 0,001).
- **Experiments que no mouen el sostre:** polinomis de rating_diff, la primera jugada de les blanques (Δ AUC = +0,0005, indistingüible del control amb dades barrejades) i l'historial del jugador (Δ = +0,0064, l'únic senyal, però dins d'1 sd i descartat per la regla prefixada).
- **El criteri fixat abans de mirar el test no es compleix:** l'AUC de test (0,703) queda per sota de l'IC95 % de l'OOF ([0,711, 0,731]). Es reporta tal qual, sense reajustar res. L'IC95 % propi del test, [0,683, 0,725], sí que conté el 0,721.
- **On funciona:** l'accuracy depèn de la diferència de rating. Amb |diferència| < 50 és ≈ 0,51 (atzar), amb 50–150 és ≈ 0,61, amb 150–300 és ≈ 0,69 i amb > 300 és ≈ 0,80 al test. El calibratge és bo (ECE ≈ 0,02): p ≈ 0,7 vol dir "uns 7 de cada 10".

## Cas d'ús i límits

- **Ús:** estimar la probabilitat inicial de victòria de les blanques, detectar partides molt desequilibrades i valorar si un aparellament és just.
- **No s'ha d'usar** per decidir apostes o sancions, per a partides igualades (|diferència| < 50 és gairebé atzar), per a partides amb empat, ni fora de Lichess i del període 2013–2017.
- **Limitació del split:** el 98,7 % de les partides de test comparteixen algun jugador amb train (a través del color contrari), de manera que el leakage per jugadors es redueix però no s'elimina. Una CV amb purga de jugadors descartaria el 80–86 % de train i no és viable. Amb un model d'un sol paràmetre l'impacte mesurat és nul (AUC 0,7214 / 0,7207 / 0,7207 amb tres protocols).

## Millores possibles

1. Historial del jugador estrictament anterior en el temps(edge_diff), l'únic senyal detectat.
2. Incertesa del rating (p. ex. la desviació de Glicko): hi ha molts ratings 1500, que probablement són valors inicials.
3. Tasques amb més informació (jugades, temps de rellotge, avaluació de motor) o amb els empats com a tercera classe.
4. Validació externa i temporal per eliminar del tot el leakage residual per jugadors.

## Declaració de us de IA.

| | La vostra resposta |
|---|---|
| Quina eina heu fet servir | Claude |
| Per a què exactament | Generar el codi dels gràfics i el codi del segon experiment de la fase 4. |
| Com heu verificat el que us ha donat | He comprovat que els gràfics representessin correctament allò que volíem mostrar i que els valors dels eixos tinguessin sentit lògic. |
| Què heu decidit vosaltres | El codi de les funcions i les respostes escrites són meves. |
| Què no heu delegat | La lògica ni el raonament dels experiments. Només hem delegat la generació del codi dels gràfics amb plt, ja que considerem que és una part poc relacionada amb els continguts de l'assignatura i que la IA és una bona eina per a la representació visual de les dades. |
