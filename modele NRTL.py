import numpy as np
import matplotlib.pyplot as plt

def nrtl_binary(x1, T, a12, a21, alpha):
    """
    Calcul des coefficients d'activité avec le modèle NRTL binaire

    Paramètres
    ----------
    x1 : float ou array
        Fraction molaire du constituant 1 (éthanol)
    T : float
        Température (K)
    a12, a21 : float
        Paramètres d’énergie (K)
    alpha : float
        Paramètre de non-randomness

    Retour
    ------
    gamma1, gamma2 : float ou array
        Coefficients d’activité
    """
# Pour un binaire : x1 + x2 = 1 (définition des fractions molaires)
    x2 = 1 - x1
    
    # Paramètres tau
    tau12 = a12 / T
    tau21 = a21 / T
"""
Dans le modèle NRTL, on définit :
tau_ij = (g_ij - g_jj) / (R*T)
où g_ij représente une énergie d'interaction (Gibbs d'excès locale) entre i et j.
Interprétation :
tau12 mesure "l'effet" de la molécule 2 sur la molécule 1 (interaction locale autour de 1).
tau21 mesure "l'effet" de la molécule 1 sur la molécule 2.
Plus |tau_ij| est grand, plus l'interaction est forte => plus la solution est non idéale.
Quand T augmente, tau diminue (si a_ij constant), donc la non-idéalité peut diminuer.
"""
    

    # Paramètres G
    G12 = np.exp(-alpha * tau12)
    G21 = np.exp(-alpha * tau21)
"""
NRTL utilise un coefficient de non-randomness alpha (0.2~0.47 souvent),
et définit :
G_ij = exp(-alpha_ij * tau_ij)

Rôle :
G_ij pondère l'influence des interactions locales.
alpha contrôle la "non-randomness" (à quel point le mélange n'est pas aléatoire).
Si alpha=0 => exp(0)=1 => simplification vers comportements plus "random".

"""

    # ln(gamma1)
    term1_gamma1 = tau21 * (G21 / (x1 + x2 * G21))**2
    term2_gamma1 = tau12 * G12 / (x2 + x1 * G12)**2
    ln_gamma1 = x2**2 * (term1_gamma1 + term2_gamma1)
"""
 NRTL donne des expressions de ln(gamma_i) basées sur :
     la composition (x1, x2)
     les interactions tau_ij
     les poids G_ij
 Ici on utilise la forme binaire classique (structure standard en NRTL).
    
    Remarque importante pour ton rapport :
    ln(gamma) est calculé d'abord car NRTL fournit ln(gamma_i),
    ensuite on exponentie : gamma_i = exp(ln(gamma_i)).

    -------------------------
    ln(gamma1)
    -------------------------
    Les dénominateurs (x1 + x2*G21) et (x2 + x1*G12) représentent des "normalisations"
    locales : ils mesurent le voisinage effectif autour de 1 et autour de 2.
    
    Le code sépare ln(gamma1) en 2 contributions :
     - term1_gamma1 : contribution via (tau21, G21) (interaction 1<->2 vue via 21)
     - term2_gamma1 : contribution via (tau12, G12)
    
    La présence de x2^2 signifie que l’influence sur γ1 dépend fortement de la quantité
    de l’autre composant (2) dans le mélange (effet logique : si x2→0, γ1→1).
    """

    # ln(gamma2)
    term1_gamma2 = tau12 * (G12 / (x2 + x1 * G12))**2
    term2_gamma2 = tau21 * G21 / (x1 + x2 * G21)**2
    ln_gamma2 = x1**2 * (term1_gamma2 + term2_gamma2)
"""
Même logique symétrique pour le composant 2.
    Ici l’influence dépend de x1^2 :
    - si x1→0, alors ln(gamma2)→0 => gamma2→1 (comportement idéal à dilution).
"""

    gamma1 = np.exp(ln_gamma1)
    gamma2 = np.exp(ln_gamma2)
"""
gamma_i mesure la non-idéalité :
    - gamma=1 => idéal
    - gamma>1 => interactions défavorables / "activité" plus élevée
    - gamma<1 => interactions favorables / "stabilisation"
"""

    return gamma1, gamma2


# Paramètres pour Éthanol (1) – Eau (2)
T = 298.15        # K (25 °C)
a12 = -0.8009
a21 = 1239.5
alpha = 0.3
"""
Ces valeurs (a12, a21, alpha) viennent généralement d'un ajustement expérimental VLE
ou d'une table de paramètres NRTL.
"""

# Domaine de composition
x1_range = np.linspace(0.001, 0.999, 100)
## Ici, on calcule gamma1 et gamma2 pour x1 variant de ~0 à ~1
# (on évite 0 et 1 EXACTS pour éviter des divisions par zéro ou instabilités numériques)


gamma1_vals, gamma2_vals = nrtl_binary(x1_range, T, a12, a21, alpha)
#gamma1_vals et gamma2_vals sont des tableaux : gamma(x1)

# Affichage des résultats
print("Résultats NRTL pour Éthanol (1) - Eau (2) à T = 25 °C")
print("=" * 60)
print(f"{'x_ethanol':<12} {'gamma_ethanol':<18} {'gamma_eau':<18}")
print("-" * 60)

for i in [0, 24, 49, 74, 99]:
    print(f"{x1_range[i]:<12.3f} {gamma1_vals[i]:<18.4f} {gamma2_vals[i]:<18.4f}")

# Coefficients à dilution infinie
gamma1_inf = nrtl_binary(0.001, T, a12, a21, alpha)[0]
gamma2_inf = nrtl_binary(0.999, T, a12, a21, alpha)[1]
"""
Concept thermodynamique important :
gamma1_inf : activité de 1 quand 1 est à dilution infinie dans 2
 x1 → 0, mélange presque pur en 2
gamma2_inf : activité de 2 quand 2 est à dilution infinie dans 1
 x1 → 1, mélange presque pur en 1
Ces valeurs donnent une idée de la force d'interaction à très faible concentration.
"""

print("\nCoefficients à dilution infinie :")
print(f"gamma1^inf (éthanol dans eau) = {gamma1_inf:.4f}")
print(f"gamma2^inf (eau dans éthanol) = {gamma2_inf:.4f}")

# Graphique
plt.figure(figsize=(10, 6))
plt.plot(x1_range, gamma1_vals, 'b-', linewidth=2, label='γ éthanol')
plt.plot(x1_range, gamma2_vals, 'r-', linewidth=2, label='γ eau')
#Intérêt :
# visualiser la non-idéalité selon la composition
# repérer zones d'interactions fortes (pics/creux)
plt.axhline(y=1, linestyle='--', alpha=0.4)
# Ligne horizontale y=1 : référence "mélange idéal"

plt.xlabel("Fraction molaire d'éthanol, x₁", fontsize=12)
plt.ylabel("Coefficient d'activité γ", fontsize=12)
plt.title("Coefficients d'activité – Système Éthanol / Eau (NRTL, 25 °C)",
          fontsize=13, fontweight='bold')

plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.xlim(0, 1)
# Limites d'axes : x dans [0,1], y adaptée à la valeur max (inclut dilution infinie)
plt.ylim(0, max(gamma1_inf, gamma2_inf) * 1.1)

plt.tight_layout()
plt.savefig("nrtl_ethanol_eau.png", dpi=300, bbox_inches='tight')
plt.show()