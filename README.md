# Section 6 : approche multi-vues pour la caractérisation de scènes 3D

## Sujet

La page du cours présente l'approche [MVCNN](https://vis-www.cs.umass.edu/mvcnn/) :
un objet 3D est décrit par plusieurs images prises sous différents angles, chaque
image passe dans le même réseau, puis un « view pooling » réunit les résultats
avant la classification. La page ne donne pas de consigne écrite ; j'ai donc
reproduit ce principe avec deux descripteurs et mesuré l'apport des vues multiples.

## Données

[Google Scanned Objects](https://research.google/blog/scanned-objects-by-google-research-a-dataset-of-3d-scanned-common-household-items/)
(objets réels scannés, licence CC BY 4.0), récupérés depuis la collection
GoogleResearch de [Gazebo Fuel](https://fuel.gazebosim.org/). Chaque objet y est
fourni avec 5 images vues sous des angles différents (`0.jpg` à `4.jpg`, 640x460) ;
aucun rendu 3D n'a donc été calculé ici.

- 5 catégories : chaussure, jouet, bouteille, sac, boîtier de jeu ou de film.
- 21 objets par catégorie, soit 105 objets et 525 images. Tirage avec la graine 42,
  liste dans [manifest.csv](manifest.csv).
- Les images sont rangées dans `C:\GSO\<catégorie>\<catégorie>_NN\<vue>.jpg`.

![Les 5 vues d'un objet par catégorie](images/vues.png)

## Méthode

- **Test : leave-one-out.** Avec si peu d'objets, chacun est testé contre les 104
  autres (plus proche voisin, distance SAD ou cosinus). Le hasard donne 20 %.
- **Préparation :** le fond blanc est retiré, l'objet est centré dans un carré
  (150x150 pour le LBP, 224x224 pour le réseau).
- **Réunir les vues**, quatre façons : la vue de face seule, les 5 descripteurs
  mis bout à bout, le **maximum** valeur par valeur (le view pooling du schéma),
  ou la moyenne.

### [lbp/](lbp/) : LBP, comme aux sections 1 à 4

Histogramme de 256 codes (simple échelle), ou pyramide de 14 blocs (3584 valeurs,
section 4), calculé sur chaque vue.

### [cnn/](cnn/) : réseau pré-entraîné

[MobileNetV2](https://github.com/onnx/models) (fichier `mobilenetv2-12.onnx`,
licence Apache 2.0, entraîné sur ImageNet), lu avec le module `dnn` d'OpenCV.
**Il n'est pas réentraîné** : on récupère les 1280 valeurs qui précèdent sa
couche de classification, et elles servent de descripteur de la vue.

## Résultats

![Comparaison](images/comparaison.png)

| Descripteur | 1 vue | 5 vues bout à bout | 5 vues maximum | 5 vues moyenne |
|---|---|---|---|---|
| LBP simple (256 valeurs) | 72,4 % | 85,7 % | 84,8 % | 88,6 % |
| LBP multi-échelle (3584 valeurs) | 85,7 % | 89,5 % | 91,4 % | 91,4 % |
| CNN, SAD (1280 valeurs) | 96,2 % | 98,1 % | 99,05 % | 97,1 % |
| CNN, cosinus (1280 valeurs) | 96,2 % | 99,05 % | 98,1 % | 98,1 % |

Détail par catégorie dans [lbp/resultats.csv](lbp/resultats.csv) et
[cnn/resultats.csv](cnn/resultats.csv).

Sorties des programmes :

![Sortie LBP](images/capture_lbp.png)

![Sortie CNN](images/capture_cnn.png)

## Analyse

- **Plusieurs vues améliorent la reconnaissance** avec les deux descripteurs :
  +16 points pour le LBP simple (72,4 à 88,6 %), +6 pour le LBP multi-échelle, +3
  pour le CNN.
- **Réunir les vues par maximum ou moyenne** donne un descripteur 5 fois plus petit
  que la mise bout à bout, pour un résultat comparable. Les écarts entre maximum,
  moyenne et bout à bout (un ou deux objets sur 105) ne permettent pas de
  désigner un gagnant.
- **Le CNN pré-entraîné est nettement meilleur que le LBP** : 96,2 % avec une
  seule vue, contre 85,7 % pour le meilleur LBP.
- Les jouets sont la catégorie la plus difficile pour le LBP (14 sur 21 au mieux),
  car leurs formes et couleurs varient beaucoup.
- **Limites :** le réseau a vu des chaussures, sacs et bouteilles pendant son
  entraînement sur ImageNet. Les objets d'une même catégorie sont parfois des
  produits très proches (même gamme), ce qui favorise le plus proche voisin.
  Un seul tirage de 105 objets : un objet de plus ou de moins change le score de
  près d'un point.

## Lancer

```text
LBP.exe [dossier_des_objets]                        lbp/main.cpp   (défaut : C:/GSO)
LBP.exe [dossier_des_objets] [modele.onnx]          cnn/main.cpp   (défaut : C:/GSO C:/modeles/mobilenetv2-12.onnx)
```

## Environnement

- Windows 11, Visual Studio Community 2026 (C++), OpenCV 4.14.0
- Intel Core Ultra 7 256V, 16 Go de RAM, sans carte graphique dédiée

## Compiler un programme

1. Créer un projet « Application console » C++ et remplacer son code par le
   `main.cpp` voulu (`lbp/` ou `cnn/`).
2. Dans les propriétés du projet (plateforme x64), en supposant OpenCV extrait dans `C:\opencv` :

| Réglage | Valeur |
|---|---|
| C/C++ → Général → Autres répertoires Include | `C:\opencv\build\include` |
| Éditeur de liens → Général → Répertoires de bibliothèques | `C:\opencv\build\x64\vc16\lib` |
| Éditeur de liens → Entrée → Dépendances (Debug) | `opencv_world4140d.lib` |
| Éditeur de liens → Entrée → Dépendances (Release) | `opencv_world4140.lib` |
| Débogage → Environnement | `PATH=C:\opencv\build\x64\vc16\bin;%PATH%` |

3. Lancer avec `Ctrl+F5`.

## Données et modèle (non inclus)

- Images : collection GoogleResearch de [Gazebo Fuel](https://fuel.gazebosim.org/),
  fichiers `thumbnails/0.jpg` à `4.jpg` des 105 objets de [manifest.csv](manifest.csv)
  (colonne `nom`). Les images appartiennent à Google Research, licence CC BY 4.0.
- Modèle : [mobilenetv2-12.onnx](https://github.com/onnx/models/tree/main/validated/vision/classification/mobilenet)
  à placer dans `C:\modeles`.

## Autres sections

- [Section 1](https://github.com/seydi-alioune-gueye/lbp-section1-descripteur)
- [Section 2](https://github.com/seydi-alioune-gueye/lbp-section2-classification)
- [Section 3](https://github.com/seydi-alioune-gueye/lbp-section3-metriques)
- [Section 4](https://github.com/seydi-alioune-gueye/lbp-section4-multiechelle)
- [Section 5](https://github.com/seydi-alioune-gueye/lbp-section5-augmentation)
- [Deep learning (Keras)](https://github.com/seydi-alioune-gueye/lbp-section8-deeplearning)
