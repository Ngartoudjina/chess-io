# Chessio

Assistant « meilleur coup » hors-ligne pour Ubuntu : à partir d'une capture
d'écran d'un échiquier Chess.com et de la couleur au trait, il reconstitue la
position (FEN) et affiche le meilleur coup.

Le cahier des charges complet est dans
[Cahier_des_charges_meilleur_coup.pdf](Cahier_des_charges_meilleur_coup.pdf).

> **Cadre d'utilisation.** Chess.com interdit toute aide d'un moteur pendant une
> partie en cours. Chessio est destiné à l'analyse de parties terminées, aux
> parties contre les bots, aux problèmes et à l'étude, et ne joue jamais à la
> place de l'utilisateur.

## État d'avancement

| Lot | Contenu | État |
|-----|---------|------|
| L0 — Socle | Dépôt, environnement, FEN → Stockfish, CI | ✅ terminé |
| L1 — Chaîne minimale | Capture → coup, un thème, orientation automatique | ✅ recette passée : 20/20 captures réelles |
| L2 — Vision robuste | Réseau des cases, tout thème, sans calibration | ✅ 21/21 captures (dont téléphone) |
| L3 — Moteur maison v1 | Python, négamax alpha-bêta, UCI | ✅ perft exact, Elo mesuré |
| L4 — Moteur maison v2 | Rust + shakmaty, réglage Texel | ✅ v0.4 : ≈ 2 700 Elo, évaluation réglée, multi-cœurs |
| L5 — Évaluation apprise | Petit réseau NNUE | à faire |
| L6 — Finition | AppImage, mises à jour, lanceur, documentation | 🚧 AppImage et mises à jour en place |

## Installer et partager

Chessio se distribue en **un seul fichier**, `Chessio-<version>-x86_64.AppImage`,
publié sur la page [Releases](https://github.com/Ngartoudjina/chess-io/releases/latest) :
téléchargez-le, rendez-le exécutable (clic droit → Propriétés → Autoriser
l'exécution) et ouvrez-le. Rien d'autre à installer (Python, Qt, Stockfish et le
moteur maison sont dedans).

**Mises à jour** : menu ⋮ → « Rechercher une mise à jour » ; Chessio télécharge la
nouvelle version, remplace son fichier et redémarre. La vérification peut se faire
au démarrage (option du même menu, désactivée par défaut : aucun accès réseau sans
votre accord). **Partager** : menu ⋮ → « Partager Chessio » copie le lien.

**Publier une version** : changer `__version__` (`src/chessio/__init__.py`) et
`version` (`pyproject.toml`), puis pousser une étiquette `v<version>` : GitHub
construit l'AppImage et la publie (`.github/workflows/publication.yml`). En local :
`packaging/construire_appimage.sh`.

**Lanceur Ubuntu** (version de développement) : `chessio installer` ajoute Chessio
au menu des applications, avec son logo.

## Installation (développement)

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
scripts/fetch_stockfish.sh      # Stockfish 19, binaire « universal », dans engines/
```

Un autre Stockfish peut être utilisé via `CHESSIO_STOCKFISH=/chemin/vers/stockfish`
ou s'il est présent dans le `PATH`.

## Utilisation

### Interface graphique

```bash
.venv/bin/chessio gui
```

**Un seul geste : collez la capture** (Ctrl+V), glissez-la dans la fenêtre ou
ouvrez-la (Ctrl+O). Tout le reste est automatique :

- **Première utilisation** : la première capture doit montrer la **position
  initiale** dans votre thème Chess.com habituel ; Chessio y apprend vos pièces et
  vos couleurs, une fois pour toutes (Menu ⋮ → Recalibrer pour recommencer).
- **Orientation** (Blancs ou Noirs en bas) : lue sur les coordonnées écrites sur
  les cases — gardez le réglage Chess.com « Coordonnées : à l'intérieur du
  plateau ». À défaut, déduite de la structure de pions ; sinon Chessio vous la
  demande.
- **Trait** : déduit du **dernier coup surligné** (ou d'un roi en échec) ; sinon
  choisissez-le (boutons Blancs / Noirs, touches W / B), l'indication passe en
  orange pour vous le rappeler.
- **Prise en passant** : déduite du dernier coup quand un pion vient d'avancer de
  deux cases.
- **Analyse progressive** : le meilleur coup s'affiche aussitôt et s'affine en
  direct ; barre d'évaluation, chances gain / nulle / perte, trois coups au choix
  (cliquez sur une ligne pour voir sa flèche). « Approfondir » (Espace) analyse
  10 s, Échap arrête.
- **Correction en un clic** : une case incertaine est marquée en rouge et aucun
  coup n'est proposé tant qu'elle n'est pas vérifiée ; cliquez sur une case pour
  choisir la bonne pièce.

**Mode capture (parties contre les bots)** : bouton « Capturer » (F5), ou menu ⋮ →
« Mode capture ». Choisissez où vous jouez :

- **Une fenêtre de l'ordinateur** : GNOME présente les fenêtres ouvertes, avec leur
  aperçu ; choisissez celle de votre partie (navigateur, application d'échecs…) et
  indiquez votre camp. Chessio capture alors cette fenêtre, et seulement elle, même
  déplacée ou partiellement recouverte, **toutes les 3 secondes** : dès que
  l'échiquier change et que c'est à votre camp de jouer, le meilleur coup s'affiche
  (une image inchangée n'est pas relue ; la pendule du site est ignorée). Dans la
  carte « Capture », « Manuelle (F5) » revient à une capture par appui sur F5. Tant que la capture est active, GNOME montre son indicateur de
  partage d'écran ; menu ⋮ → « Changer de fenêtre capturée » pour en prendre une
  autre. Si l'échiquier n'est pas trouvé, « Délimiter… » l'indique une fois : la zone
  suit la fenêtre tant qu'elle garde sa taille. Sous Wayland, seule cette voie
  (portail ScreenCast et PipeWire) permet de capturer une fenêtre ; elle utilise
  PyGObject et GStreamer du système (paquets `python3-gi` et `gstreamer1.0-pipewire`,
  présents sur Ubuntu). À défaut, Chessio capture tout l'écran et vous délimitez
  l'échiquier une fois.
- **Le téléphone** branché en USB (débogage USB activé) : son écran est capturé à
  chaque appui sur F5.

**Raccourci global** : en mode capture, **Ctrl+Alt+C** capture la partie depuis
n'importe quelle fenêtre, celle de votre partie comprise, sans revenir à Chessio
(F5 n'agit que dans Chessio, et recharge la page dans un navigateur). La première
fois, GNOME demande de confirmer le raccourci ou d'en choisir un autre (portail
GlobalShortcuts) ; il se modifie ensuite dans Paramètres → Applications → Chessio.
Le camp joué se change à tout moment dans la carte « Capture » ; « Nouvelle
partie » (Ctrl+N) recommence.

Raccourcis : Ctrl+V coller, Ctrl+O ouvrir, W / B trait, F retourner l'échiquier,
Espace approfondir, Échap arrêter, Ctrl+Maj+C copier la FEN. La FEN est aussi
modifiable directement sous l'échiquier (Entrée pour analyser).

### Moteur maison (lots L3 et L4)

Le projet a son propre moteur d'échecs, en deux versions :

- **v0.4 en Rust** (lot L4, `moteur-rs/`) : génération des coups par bitboards
  et tables d'attaque « magiques » (shakmaty) ; **≈ 2 700 Elo** sur un seul cœur,
  et il sait se servir de tous les cœurs (option UCI `Threads`) ;
- **v0.2 en Python** (lot L3, `chessio/moteur/`) : sert à mettre au point les
  algorithmes, ≈ 1 700 Elo.

Recherche (v0.4) : négamax alpha-bêta à fenêtre nulle (PVS), approfondissement
itératif avec fenêtres d'aspiration (le meilleur coup d'une itération interrompue
est gardé), table de transposition partagée sans verrou entre les fils (Lazy SMP),
hachage de Zobrist incrémental, échange statique (SEE), coup nul adaptatif,
élagages (statique, rasoir, frontière, coups tardifs, historique, SEE), réduction
itérative interne, réductions des coups tardifs modulées par l'historique,
quiescence sans les prises perdantes. Ordre des coups : coup de la table (essayé
avant de générer les autres), bonnes prises, coups tueurs, coup réfutation,
historiques papillon et de continuation, mauvaises prises.

Évaluation (v0.4) : 533 caractéristiques pondérées chacune pour le milieu et la
finale de partie : matériel, tables pièce-case, pions passés (voie libre, distance
des rois), soutenus, doublés et isolés, paire de fous, tours sur colonne ouverte,
abri et attaque du roi, mobilité, menaces, pièces en prise, trait. Les 1 066 poids
sont **réglés automatiquement** (méthode Texel), hors ligne :
`scripts/regler_evaluation.py` fait jouer le moteur contre lui-même, fait noter les
positions calmes par Stockfish (compteur des 50 coups remis à zéro, sans quoi
Stockfish réduit ses notes), puis ajuste les poids (descente de gradient, NumPy)
pour que l'évaluation suive celle de Stockfish. Les caractéristiques trop rares
gardent leur poids de départ ; l'erreur est contrôlée sur des blocs de positions
mis de côté (une même partie ne sert pas aux deux).

```bash
.venv/bin/python scripts/regler_evaluation.py --donnees 5000  # parties + notes (≈ 1 h)
.venv/bin/python scripts/regler_evaluation.py                 # → moteur-rs/src/params.rs
cargo build --release --manifest-path moteur-rs/Cargo.toml
```

**Mesurer un changement** : `scripts/tournoi.py` fait jouer deux moteurs l'un
contre l'autre, plusieurs parties à la fois, sur 300 ouvertures équilibrées jouées
avec les deux couleurs (`scripts/ouvertures.fen`), et donne l'écart d'Elo avec son
intervalle de confiance. `stockfish:2500` désigne Stockfish bridé à 2 500 Elo.
Seules les fins réelles comptent (une répétition seulement « réclamable » ne termine
pas la partie) ; un moteur qui plante perd la partie et il est relancé.

```bash
.venv/bin/python scripts/tournoi.py nouveau ancien --parties 400 --temps 0.05
.venv/bin/python scripts/tournoi.py moteur-rs/target/release/chessio-moteur stockfish:2500 --temps 0.3
```

Les deux parlent UCI comme Stockfish. « maison » (interface : Réglages → Moteur
d'analyse ; ligne de commande : `--moteur maison`) désigne la version Rust si
elle est compilée, sinon la version Python (`--moteur maison-python` la force).

```bash
# Compiler le moteur Rust (Rust installé avec rustup)
cargo build --release --manifest-path moteur-rs/Cargo.toml

.venv/bin/chessio analyse "<FEN>" --moteur maison
printf 'position startpos\ngo perft 5\nquit\n' | moteur-rs/target/release/chessio-moteur
.venv/bin/python -m chessio.moteur            # version Python, en UCI
```

**Match en direct** : `chessio match` ouvre une fenêtre où le moteur maison affronte
Stockfish, bridé au niveau voulu, coup par coup (pause, vitesse réglable). Le score
donne une estimation de son Elo avec un intervalle de confiance à 95 %.

```bash
.venv/bin/chessio match --elo 1800 --parties 20 --temps 0.3          # fenêtre en direct
.venv/bin/chessio match --elo 1800 --sans-fenetre --pgn parties.pgn  # en texte
```

### Jouer contre l'IA

`chessio jouer` (ou menu ⋮ → « Jouer contre l'IA », Ctrl+J) : choisissez vos pièces
et le niveau de l'IA (Stockfish bridé de 1 320 à 2 800 Elo, pleine force, ou le moteur
maison), puis jouez en cliquant la pièce et sa case d'arrivée. Un coach (Stockfish
à pleine force) affiche l'évaluation et donne un indice sur demande (H) ;
Ctrl+Z annule votre dernier coup.

**Assistant** : à chaque tour, un panneau commente la partie en français — qualité
de votre dernier coup (excellent, imprécision, erreur, gaffe) et meilleure
alternative, intention du coup adverse (attaque, fourchette, échec…), **menace**
de l'adversaire (ce qu'il jouerait s'il rejouait), **pièges** (pièces en prise,
prises empoisonnées, mat en vue), conseils de **stratégie** selon la phase de jeu
et la structure, et plan du moteur. Tout est calculé hors-ligne (`chessio/coach.py`).

### Ligne de commande

```bash
# Calibration (une fois) sur une capture de la position initiale
.venv/bin/chessio calibrer position_initiale.png

# Capture d'écran → meilleur coup (trait déduit du dernier coup surligné)
.venv/bin/chessio capture partie.png
.venv/bin/chessio capture partie.png --trait b --multipv 3   # trait imposé

# FEN complète
.venv/bin/chessio analyse "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"

# Placement seul + couleur au trait (les droits de roque sont déduits)
.venv/bin/chessio analyse rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR --trait b --multipv 3 --temps 2
```

Une position invalide (deux rois, pion en 1re/8e rangée, camp sans le trait en
échec…) est refusée avec la liste des cases en cause : aucun coup n'est proposé.

## Organisation

```
src/chessio/
  vision/board.py      localisation du plateau, découpe en 64 cases (EF-02)
  vision/templates.py  calibration et classification par gabarits (EF-05)
  vision/orientation.py  orientation par les coordonnées affichées (EF-04)
  vision/lastmove.py   dernier coup surligné : trait et prise en passant
  vision/ops.py        opérations d'image communes (NumPy)
  vision/synthetic.py  captures synthétiques pour les tests
  recognize.py         capture + trait → position validée (seule jonction vision/moteur)
  position.py          construction de la FEN (roque déduit) et validation (EF-06, EF-07)
  moteur/              moteur maison v1 : évaluation, recherche, perft, protocole UCI (L3)
  engine.py            moteur UCI dans un processus séparé : analyse progressive,
                       interruptible, MultiPV, chances gain/nulle/perte (EF-08, EF-10)
  capture_fenetre.py   capture d'une fenêtre choisie (portail ScreenCast, PipeWire) ;
                       exécuté par le Python du système, piloté par ui/fenetre.py
  raccourci_global.py  raccourci clavier global (portail GlobalShortcuts) ; Python du
                       système, piloté par ui/raccourci.py
  ui/                  interface PySide6 : fenêtre, composants, style, travail en arrière-plan
                       (EF-01, EF-03, EF-07, EF-09, EF-11)
  __main__.py          ligne de commande
moteur-rs/src/         moteur maison en Rust (L4) :
  search.rs            recherche (PVS, élagages, historiques, plusieurs fils)
  eval.rs, params.rs   évaluation par caractéristiques et ses poids réglés
  table.rs             table de transposition partagée sans verrou
  main.rs              protocole UCI, perft, relevé des caractéristiques (traits)
tests/                 pytest (règles, vision, moteur, CLI, interface hors écran)
scripts/               téléchargement de Stockfish, recette sur captures réelles,
                       tournois entre moteurs, réglage de l'évaluation
```

## Tests

```bash
.venv/bin/ruff check .
.venv/bin/pytest
```

Recette sur captures réelles (lot L1) : `scripts/evaluer_captures.py --instructions img/A_CAPTURER.md`
écrit la liste des 20 positions à capturer ; une fois les captures dans `img/` :

```bash
.venv/bin/python scripts/evaluer_captures.py --calibration img/00.png --dossier img
```

Les captures restent locales (`img/` est ignoré par Git) : les graphismes des
pièces de Chess.com ne sont pas libres.

Résultat de la recette L1 (13/11/2026, thème vert, cases de 95 px) : 20/20
positions exactes, 1 280/1 280 cases, orientation 20/20 par les coordonnées
(dont 7 captures où le camp au trait n'est pas en bas), 450 ms au plus.

Résultat de la recette L3 (13/11/2026, moteur maison 0.1) :

| Test | Résultat |
|---|---|
| Perft, position initiale, profondeur 3 | 8 902 nœuds, exact |
| Perft, position initiale, profondeur 5 | 4 865 609 nœuds, exact (14 s) |
| Perft Kiwipete, profondeur 4 | 4 085 603 nœuds, exact |
| Match contre Stockfish bridé à 1 320 Elo (20 parties, 0,3 s/coup) | 18/20 (+18 =0 −2) |
| Match contre Stockfish bridé à 1 800 Elo (20 parties, 0,3 s/coup) | 6,5/20 (+3 =7 −10) |
| **Elo estimé** (40 parties combinées) | **≈ 1 680** (1 550 à 1 820 à 95 %) |

L'échelle est celle du réglage `UCI_Elo` de Stockfish, à 0,3 s par coup : c'est
une estimation de niveau, pas un classement officiel. La vitesse du moteur Python
(~25 000 positions/s, profondeur 5 en une seconde) est sa principale limite ; le
portage en Rust (lot L4) vise surtout à la multiplier.

Résultat de la recette L4 (13/11/2026, moteur Rust 0.3, même protocole) :

| Test | Résultat |
|---|---|
| Perft, position initiale, profondeur 5 | 4 865 609 nœuds, exact (68 ms, 210 × plus rapide qu'en Python) |
| Évaluation identique à la version Python | 200 positions sur 200 |
| Vitesse et profondeur en 1 s | ≈ 1,3 million de positions/s, profondeur 9 à 11 |
| Match contre Stockfish bridé à 2 200 Elo (20 parties) | 14/20 (+13 =2 −5) |
| Match contre Stockfish bridé à 2 500 Elo (20 parties) | 8,5/20 (+7 =3 −10) |
| **Elo estimé** (40 parties combinées) | **≈ 2 400** (2 284 à 2 521 à 95 %) |

Objectif fixé après le lot L3 : plus de 2 200 Elo, atteint.

Résultat de la version 0.4 (27/11/2026 ; `scripts/tournoi.py`, un cœur par moteur) :

| Test | Résultat |
|---|---|
| Nouvelle recherche, contre la v0.3 (400 parties, 0,05 s/coup) | +201 Elo (+169 à +238) |
| Évaluation réglée, contre l'évaluation v0.2 (même recherche, 400 parties) | +72 Elo (+41 à +105) |
| **v0.4 contre v0.3** (300 parties, 0,05 s/coup) | **+306 Elo** (+259 à +363), 85 % des points |
| Match contre Stockfish bridé à 2 600 Elo (40 parties, 0,3 s/coup) | 26/40 (+24 =4 −12) |
| Match contre Stockfish bridé à 2 800 Elo (40 parties, 0,3 s/coup) | 13,5/40 (+5 =17 −18) |
| **Elo estimé** (80 parties combinées) | **≈ 2 700** (2 630 à 2 760 à 95 %) |
| Même protocole pour la v0.3 : contre Stockfish bridé à 2 400 Elo (40 parties) | 23,5/40, soit ≈ 2 460 |
| Profondeur atteinte en 1 s (milieu de partie) | 15 à 16, contre 10 à 11 pour la v0.3 |
| 4 fils au lieu d'un (2 s, milieu de partie) | 3,5 fois plus de positions examinées |

Les deux premières lignes ont été mesurées avec un arbitrage qui déclarait nulle une
répétition seulement réclamable ; corrigé depuis, il ne retient que les fins réelles.
Les ancrages sur Stockfish bridé restent approximatifs (de l'ordre de ±70 Elo).

Le réglage Texel de l'évaluation, prévu au lot L4, est fait : 216 974 positions
calmes, tirées de près de 4 000 parties du moteur contre lui-même et notées par
Stockfish (profondeur 9), ont réglé les 1 066 poids ; l'écart quadratique moyen avec
Stockfish (après sigmoïde) passe de 0,0198 à 0,0134 sur des blocs de positions mis de
côté.

Résultat de la recette L2 (14/11/2026, sans calibration) : 21/21 positions
(20 Chess.com + 1 capture de téléphone d'une autre application), 1 344/1 344 cases,
orientation 21/21 par lecture des coordonnées, 300 ms au plus. Généralisation : le
modèle entraîné sans les pièces du téléphone lisait déjà 63 cases sur 64 de cette
capture. Réseaux en NumPy (`chessio/vision/cnn.py`, ~95 000 poids) plutôt que
PyTorch/ONNX : la connexion rendait PyTorch (200 Mo) impraticable ; réentraînement
avec `scripts/entrainer_cases.py` et `scripts/entrainer_coordonnees.py`.

## Licence

GPL 3 ou ultérieure (python-chess, shakmaty et Stockfish sont sous GPL 3).
