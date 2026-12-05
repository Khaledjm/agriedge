# agriedge
## Évaluation du modèle de prévision
Données : Adamo, Colizzi, Dimauro, Guerriero, Lomonte, « Soil Moisture, Irrigation Actuator and Weather Dataset from a Multi-Sector Precision-Irrigation », Mendeley Data, DOI 10.17632/c837v6p8ph.2, licence CC BY 4.0.

Objectif : prévoir l'humidité du sol à 24 h. Validation à origine glissante sur les périodes où le capteur varie (zones 1, 2, 4 et 5, mars à août 2025).

Résultat : le modèle linéaire réduit l'erreur de 16 à 32 % par rapport à la persistance en mai, mais ne la bat pas en juillet quand le régime change. Les variables construites `water_vol_to_24h`, `target_mean_24h` et `real_moisture_delta` sont exclues (fuite de données).

Limites : choix des mois actifs fait après avoir observé la persistance ; zones qui partagent la même météo ; zone 3 écartée (peu de données, pH aberrant).