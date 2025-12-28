import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1) Paramètres de groupes UNIFAC : 
#    Chaque groupe k possède :
#    - R_k : paramètre de volume
#    - Q_k : paramètre de surface
# ============================================================
GROUPS_RQ = {
    "CH3":   {"R": 0.9011, "Q": 0.848},
    "CH2":   {"R": 0.6744, "Q": 0.540},
    "CH":    {"R": 0.4469, "Q": 0.228},
    "C":     {"R": 0.2195, "Q": 0.000},
    "OH":    {"R": 1.0000, "Q": 1.200},   # OH (alcool)
    "H2O":   {"R": 0.9200, "Q": 1.400},
    "CH3CO": {"R": 1.6724, "Q": 1.488},   # cétone
    "CHO":   {"R": 0.9980, "Q": 0.948},   # aldéhyde
    "COOH":  {"R": 1.3013, "Q": 1.224},   # acide
}


# ============================================================
# 2) Représentation d’une molécule par décomposition en groupes
#    Exemple  :
#    Ethanol (CH3-CH2-OH) = 1*CH3 + 1*CH2 + 1*OH
# ============================================================
class MoleculeUNIFAC:
    """
    Molécule définie par sa décomposition en groupes UNIFAC :
    groups = { 'nom_groupe' : nombre }

    Calcul  :
    - r_i = Σ_k ν_k^(i) * R_k  
    - q_i = Σ_k ν_k^(i) * Q_k   
    """

    def __init__(self, name: str, groups: dict):
        self.name = name
        self.groups = groups

        # Calcul de r_i et q_i à partir des groupes (Eq 22-23)
        self.r = 0.0
        self.q = 0.0

        for g, nu in groups.items():
            if g not in GROUPS_RQ:
                raise ValueError(f"Groupe '{g}' non défini dans GROUPS_RQ.")

            self.r += nu * GROUPS_RQ[g]["R"]
            self.q += nu * GROUPS_RQ[g]["Q"]

    def __repr__(self):
        return f"{self.name}: groupes={self.groups}, r={self.r:.4f}, q={self.q:.4f}"


# ============================================================
# 3) UNIFAC : structure du modèle 
#    ln(gamma_i) = ln(gamma_i^C) + ln(gamma_i^R)
#
#    - Partie combinatorielle  : identique à UNIQUAC
#    - Partie résiduelle  : nécessite tables d'interaction de groupes
# ============================================================

def ln_gamma_combinatorial_binary(x1, mol1, mol2, z=10):
    """
    Partie combinatorielle UNIFAC (identique à UNIQUAC) - 

    Entrées :
    - x1 : fraction molaire du constituant 1
    - mol1, mol2 : molécules (avec r, q calculés via )
    - z : nombre de coordination (souvent z=10)

    Sorties :
    - ln_gamma1_C, ln_gamma2_C
    """

    x2 = 1 - x1

    # Paramètres moléculaires r_i, q_i
    r1, r2 = mol1.r, mol2.r
    q1, q2 = mol1.q, mol2.q

    # Fractions de volume φ_i (définies comme dans UNIQUAC)
    phi1 = (x1 * r1) / (x1 * r1 + x2 * r2)
    phi2 = (x2 * r2) / (x1 * r1 + x2 * r2)

    # Fractions de surface θ_i (définies comme dans UNIQUAC)
    theta1 = (x1 * q1) / (x1 * q1 + x2 * q2)
    theta2 = (x2 * q2) / (x1 * q1 + x2 * q2)

    # Paramètres l_i (terme géométrique)
    l1 = (z / 2) * (r1 - q1) - (r1 - 1)
    l2 = (z / 2) * (r2 - q2) - (r2 - 1)

    #  ln(gamma_i^C)
    ln_gamma1_C = 
        np.log(phi1 / x1)
        + (z / 2) * q1 * np.log(theta1 / phi1)
        + l1
        - (phi1 / x1) * (x1 * l1 + x2 * l2)
    

    ln_gamma2_C = 
        np.log(phi2 / x2)
        + (z / 2) * q2 * np.log(theta2 / phi2)
        + l2
        - (phi2 / x2) * (x1 * l1 + x2 * l2)
    

    return ln_gamma1_C, ln_gamma2_C


def ln_gamma_residual_simplifier(x1, mol1, mol2, T):
    """
    Partie résiduelle UNIFAC  - version simplifiée.

   
      ln(gamma_i^R) = Σ_k ν_k^(i) [ ln(Γ_k) - ln(Γ_k^(i)) ]

    Cette contribution dépend des paramètres d’interaction entre groupes
    (tables UNIFAC). Si ces tables ne sont pas disponibles dans l’énoncé,
    on ne peut pas calculer la partie résiduelle complète.

    Ici : version simplifiée => on retourne 0 (placeholder),
    ce qui revient à tracer uniquement la contribution combinatorielle.
    """
    # Placeholder : ln(gamma1^R) = 0, ln(gamma2^R) = 0
    """
    La contribution résiduelle du modèle UNIFAC nécessite les paramètres
d’interaction entre groupes fonctionnels, qui ne sont pas disponibles
dans cette implémentation.

Un placeholder est donc utilisé :
- la structure théorique du modèle est conservée,
- la contribution résiduelle ln(gamma_i^R) est provisoirement prise
égale à zéro.

Cette approche permet de calculer la contribution combinatorielle
et de compléter ultérieurement le modèle lorsque les tables
d’interaction entre groupes seront disponibles.
"""
    return 0.0, 0.0


def unifac_simplified_binary(x1, mol1, mol2, T, z=10):
    """
    UNIFAC simplifié :
    ln(gamma_i) = ln(gamma_i^C) + ln(gamma_i^R)

    - ln(gamma^C) calculé avec Eq (21)
    - ln(gamma^R) laissé à 0 (si pas de tables d'interaction)
    """

    ln_g1_C, ln_g2_C = ln_gamma_combinatorial_binary(x1, mol1, mol2, z=z)
    ln_g1_R, ln_g2_R = ln_gamma_residual_simplified(x1, mol1, mol2, T)

    ln_g1 = ln_g1_C + ln_g1_R
    ln_g2 = ln_g2_C + ln_g2_R

    gamma1 = np.exp(ln_g1)
    gamma2 = np.exp(ln_g2)

    return gamma1, gamma2, ln_g1_C, ln_g2_C


# ============================================================
# 4) Exemple : Décomposition moléculaire (cours)
#    Ethanol = 1*CH3 + 1*CH2 + 1*OH  => r, q 
"""
Cette décomposition permet de calculer les paramètres
moléculaires r_i (volume) et q_i (surface) à partir des
paramètres des groupes (R_k, Q_k).
"""
#============================================================

ethanol = MoleculeUNIFAC("Ethanol", {"CH3": 1, "CH2": 1, "OH": 1})
"""
L’éthanol a pour formule chimique : CH3–CH2–OH

 Sa décomposition en groupes UNIFAC est donc :
 - 1 groupe CH3
 - 1 groupe CH2
 - 1 groupe OH
"""

eau = MoleculeUNIFAC("Eau", {"H2O": 1})
"""
 L’eau est représentée par un seul groupe fonctionnel UNIFAC :
 - 1 groupe H2O

De la même manière, les paramètres r_eau et q_eau sont calculés
à partir des paramètres de ce groupe.
"""
print("Décomposition moléculaire (UNIFAC) et paramètres r, q :")
print("=" * 60)
print(ethanol)  # r et q doivent correspondre au calcul du cours
print(eau)
print("=" * 60)
print()

# ============================================================
# 5) Calcul des gammas sur une plage de compositions
# ============================================================
"""
T : température du système (en Kelvin).
 Ici, T = 298.15 K correspond à une température ambiante (25 °C).

 x1_range :
 - représente une plage de fractions molaires du constituant 1 (éthanol)
 - les valeurs varient de 0.01 à 0.99 afin d’éviter les cas limites
 x = 0 et x = 1, qui peuvent poser des problèmes numériques

La fonction unifac_simplified_binary est appelée pour :
 - calculer les coefficients d’activité γ1 et γ2 du mélange
 - en utilisant le modèle UNIFAC simplifié
"""
T = 298.15  # K (exemple)
x1_range = np.linspace(0.01, 0.99, 99)

gamma1_vals, gamma2_vals, ln_g1C_vals, ln_g2C_vals = unifac_simplified_binary
    x1_range, ethanol, eau, T, z=10


# ============================================================
# 6) Affichage de quelques valeurs
# ============================================================
"""
Les valeurs affichées correspondent à différentes fractions
molaires x1 afin d’observer l’évolution des coefficients d’activité
en fonction de la composition du mélange.

 Les colonnes affichées sont :
 - x1       : fraction molaire de l’éthanol
- gamma1  : coefficient d’activité de l’éthanol
- gamma2  : coefficient d’activité de l’eau
- lnγ1C   : contribution combinatorielle de ln(γ1)
- lnγ2C   : contribution combinatorielle de ln(γ2)

Seules quelques compositions sont affichées afin d’éviter
un tableau trop long tout en conservant des points
représentatifs du domaine de composition.
"""

print("UNIFAC simplifié (partie combinatorielle dominante) - Ethanol(1)/Eau(2)")
print("=" * 70)
print(f"{'x1':<10} {'gamma1':<15} {'gamma2':<15} {'lnγ1^C':<15} {'lnγ2^C':<15}")
print("=" * 70)
for i in [0, 24, 49, 74, 98]:
print(f"{x1_range[i]:<10.3f} {gamma1_vals[i]:<15.4f} {gamma2_vals[i]:<15.4f} "
f"{ln_g1C_vals[i]:<15.4f} {ln_g2C_vals[i]:<15.4f}")
          

# ============================================================
# 7) Graphique
# ============================================================
"""
Cette partie permet de représenter graphiquement l’évolution
 des coefficients d’activité γ1 et γ2 en fonction de la fraction
molaire de l’éthanol.

L’axe des abscisses représente la fraction molaire x1
 (composition du mélange).

 L’axe des ordonnées représente les coefficients d’activité γ,
qui traduisent le degré de non-idéalité du système.

La ligne horizontale γ = 1 correspond au comportement idéal.
Un écart par rapport à cette valeur indique une non-idéalité
 du mélange.

 Le graphique permet de visualiser rapidement l’influence de
la composition sur le comportement thermodynamique du système.
"""
plt.figure(figsize=(10, 6))
plt.plot(x1_range, gamma1_vals, "b-", linewidth=2, label="γ1 (Ethanol)")
plt.plot(x1_range, gamma2_vals, "r-", linewidth=2, label="γ2 (Eau)")
plt.axhline(y=1, color="k", linestyle="--", alpha=0.3)

plt.xlabel("Fraction molaire d’éthanol x1")
plt.ylabel("Coefficient d’activité γ (UNIFAC simplifié)")
plt.title("UNIFAC simplifié - Contribution combinatorielle (Ethanol/Eau)", fontweight="bold")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("unifac_simplified_ethanol_eau.png", dpi=300, bbox_inches="tight")
plt.show()


