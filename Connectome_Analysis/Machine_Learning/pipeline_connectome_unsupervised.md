# Pipeline non supervisé pour connectomes (AVC)

Ce kit contient un script prêt à l'emploi pour:
1) charger tous vos connectomes CSV 86×86 (`connectome_{subject_id}_*.csv`) ;
2) vectoriser le triangle supérieur ;
3) standardiser + réduire la dimension (PCA, variance conservée configurable) ;
4) choisir *k* avec la silhouette (GMM sur scores PCA) ;
5) attribuer les clusters ;
6) tester leur lien avec FM et ARAT via ANCOVA (ajusté pour Age + Volume).

## Fichiers fournis
- `pipeline_connectome_unsupervised.py` — script principal
- (vous) `clinique.csv` — votre fichier clinique réel
- (vous) dossier des connectomes CSV

## Exemple d'exécution
```bash
python pipeline_connectome_unsupervised.py \  --data_dir /chemin/vers/dossier_connectomes \  --clinical_csv /chemin/vers/clinique.csv \  --output_dir ./resultats \  --min_k 2 --max_k 8 \  --pca_var 0.80
```

### Paramètres utiles
- `--id_regex`: regex pour extraire `subject_id` depuis le nom de fichier (groupe nommé `sid`). Par défaut: `connectome_(?P<sid>[^_]+).*\.csv$`
- `--pca_var`: part de variance à conserver (ex. 0.80)
- `--min_k --max_k`: plage de *k* testés pour le GMM
- `--output_dir`: où sauver graphes, clusters, et résumés OLS

## Sorties clés
- `silhouette_vs_k.png` — aide au choix de *k*
- `pca_scatter_clusters.png` — projection 2D (si possible)
- `cluster_assignments.csv` — mapping `numero` → `cluster`
- `ancova_FM_imput_M3_OLS_summary.txt`, `ancova_ARAT_imput_M3_OLS_summary.txt` — sorties statsmodels

> Astuces:
> - Vérifiez que `numero` (clinique) matche bien `{subject_id}` (chaîne) des noms de fichiers.
> - Si vos matrices ne sont pas exactement symétriques, le script les symétrise numériquement.
> - Pour plus de robustesse, vous pouvez lancer plusieurs seeds et comparer les assignations (ARI).
