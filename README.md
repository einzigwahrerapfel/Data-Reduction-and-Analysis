# Code-for-Data-Reduction-and-Analysis-of-my-Bachelorthesis-
Contains code Examples  for my Bachelorthesis: Charakterisierung entwickelter Doppelsternkandidaten mit Hilfe von Radialgeschwindigkeiten

Für die Analyse der Hot Subdwarfs wurde die  Fuktion analyze_star() aus analyse_plato_with_ccf für die PLATOSpec-Pbjekte, bzw. analyze_both_with_ccf für die Tautenburg-Objekte verwendet. Folgende Parameter wurden für den Erhalt der Radialgeschwindigkeiten variiert:
  1. Der analysierte Stern: starindex
  2. Die verwendeten Spektren: spec_index_list
  3. Das verwendete synthetische Spektrum für den SD-Stern: synt_spec_inx
  4. Der Bereich für den die CCF Berechnet werden soll: rv_max
  5. Ber Fit-Bereich um das Maximum der CCF für die Voigt-Funktion: half_window
  6. Die verwendeten Fenster für den Vergleich der Spektren: Dazu wurden die Bereiche innerhalb der Funktion manuell auskommentiert.

Für die Tautenburg Objekte mussten zusätzlich die ICRS-Koordinaten des Sterns übergeben werden. In diesem Repositorium ist die Funktion für das Objekt TYC4454-1229-1 zu finden.

Für die Analyse von TCrB wurde die analyse_objekt_tcrb... datei verwendet.
