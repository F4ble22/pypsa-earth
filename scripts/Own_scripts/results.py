import pypsa
import pandas as pd

# Gelöstes Netzwerk laden
n = pypsa.Network("results/networks/elec_s_20_ec_lcopt_Co2L-4H.nc")

# Übersicht: installierte Kapazitäten pro Carrier
print(n.statistics.installed_capacity())

# Gesamtkosten des Systems
print("Systemkosten:", n.objective, "EUR")

# Emissionen
print("CO2 Emissionen:", n.global_constraints.loc["CO2Limit", "mu"])

# Plot des Netzwerks (ouvre matplotlib window)
n.plot(bus_sizes=0.001, title="Deutschland 20 Cluster")