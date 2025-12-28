import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import simpson


def uniquac_binary(x1, T, r1, r2, q1, q2, a12, a21):
    """
    Calcul des coefficients d’activité avec le modèle UNIQUAC (binaire)
    """

    R = 8.314          # J/(mol.K)
    z = 10             # nombre de coordination
    x2 = 1 - x1

    # -----------------------------
    # Fractions de volume (phi)
    # -----------------------------
    """
     r_i représente un "volume moléculaire" (paramètre structural)
    - phi_i mesure la fraction de volume occupée par i dans le mélange
    - Cette partie appartient à la contribution combinatorielle (taille / forme)
    """
    phi1 = x1 * r1 / (x1 * r1 + x2 * r2)
    phi2 = x2 * r2 / (x1 * r1 + x2 * r2)


    # -----------------------------
    # Fractions de surface (theta)
    # -----------------------------
    """
      q_i représente une "surface moléculaire" (paramètre structural)
    - theta_i mesure la fraction de surface occupée par i
    """
    theta1 = x1 * q1 / (x1 * q1 + x2 * q2)
    theta2 = x2 * q2 / (x1 * q1 + x2 * q2)

    # -----------------------------
    # Paramètres l
    # -----------------------------
    """
    - terme géométrique qui corrige les effets de forme/taille
    - intervient seulement dans la partie combinatorielle.
    """
    l1 = (z / 2) * (r1 - q1) - (r1 - 1)
    l2 = (z / 2) * (r2 - q2) - (r2 - 1)

    # -----------------------------
    # Partie combinatorielle
    # -----------------------------
    """
    décrit la non-idéalité due à la taille/forme des molécules
    - même si interactions énergétiques = 0, cette partie peut être ≠ 0
    La partie combinatorielle du modèle UNIQUAC décrit la non-idéalité
due uniquement aux différences de taille et de forme des molécules.

Cette contribution est purement géométrique :
elle dépend des paramètres structurels r_i (volume) et q_i (surface)
elle prend en compte l’encombrement moléculaire et la façon dont
les molécules s’organisent dans l’espace

Même si les interactions énergétiques entre les molécules sont nulles
(absence d’attraction ou de répulsion), le mélange peut rester non idéal
simplement parce que les molécules n’ont pas la même taille ou la même forme.

Cette partie combinatorielle n’est PAS traitée dans le modèle NRTL,
qui considère uniquement les interactions énergétiques locales.
"""
    ln_gamma1_comb = (
        np.log(phi1 / x1)
        + (z / 2) * q1 * np.log(theta1 / phi1)
        + l1
        - (phi1 / x1) * (x1 * l1 + x2 * l2)
    )

    ln_gamma2_comb = (
        np.log(phi2 / x2)
        + (z / 2) * q2 * np.log(theta2 / phi2)
        + l2
        - (phi2 / x2) * (x1 * l1 + x2 * l2)
    )

    # -----------------------------
    # Paramètres tau (énergie d’interaction)
    # -----------------------------
    """
 Les paramètres tau_ij représentent l'effet énergétique des interactions
      entre les molécules i et j.
- a_ij est un paramètre énergétique lié à la différence d'énergie
 d'interaction entre i et j (u_ij - u_ii).
- tau_ij mesure donc la préférence (ou non) d'une molécule i à être
entourée par des molécules j.

Influence du signe et de la valeur de a_ij :
- si a_ij est grand et positif → exp(-a_ij/T) devient petit
→ interaction énergétique forte et défavorable.
- si a_ij est négatif → tau_ij devient grand
→ interaction favorable (attraction entre molécules).

 Rôle de la température :
- la température intervient directement dans tau_ij via le terme 1/T.
- quand T augmente, l'effet énergétique des interactions diminue.

Cette contribution énergétique constitue la partie résiduelle du modèle,
qui est également le cœur du modèle NRTL (contrairement à la partie combinatorielle).
"""
    tau12 = np.exp(-a12 / T)
    tau21 = np.exp(-a21 / T)

    # -----------------------------
    # Partie résiduelle
    # -----------------------------
    """
    La partie résiduelle du modèle UNIQUAC décrit la non-idéalité
causée par les interactions énergétiques entre les molécules.


Sens physique :
- cette contribution traduit l'effet des attractions ou répulsions
  entre molécules différentes (énergie d'interaction).
- elle permet de savoir "qui aime qui" dans le mélange
  (ex : acétone / chloroforme, éthanol / eau).

Les paramètres utilisés ici sont :
- q_i : surface moléculaire (pondère l'influence énergétique)
- theta_i : fraction de surface occupée par le composant i
- tau_ij : paramètre énergétique d'interaction

 (cas binaire) :
Dans un mélange binaire, les sommes Σ_j et Σ_k présentes
#dans l'équation générale UNIQUAC se réduisent à deux termes
seulement (composant 1 et composant 2).

Ainsi, les expressions mathématiques deviennent plus simples
mais gardent exactement le même sens physique que la formule générale.

 Cette partie résiduelle est équivalente, dans son principe,
à ce qui est traité par le modèle NRTL (interactions énergétiques),
 contrairement à la partie combinatorielle.
"""

    ln_gamma1_res = q1 * (
        1
        - np.log(theta1 + theta2 * tau21)
        - (theta1 / (theta1 + theta2 * tau21)
           + theta2 * tau12 / (theta2 + theta1 * tau12))
    )

    ln_gamma2_res = q2 * 
        1
        - np.log(theta2 + theta1 * tau12)
        - (theta2 / (theta2 + theta1 * tau12)
           + theta1 * tau21 / (theta1 + theta2 * tau21))
    

    # -----------------------------
    # Total
    # -----------------------------
    """
    ln(gamma_i^comb) : contribution combinatorielle
 -> non-idéalité due à la taille et à la forme des molécules
 - ln(gamma_i^res) : contribution résiduelle
 -> non-idéalité due aux interactions énergétiques entre molécules

Cette décomposition est fondamentale dans UNIQUAC :
elle permet de séparer clairement les effets géométriques
(structure des molécules) des effets énergétiques
(attraction ou répulsion entre constituants).

Après avoir calculé ln(gamma_i), on revient au coefficient d’activité
par définition thermodynamique :

gamma_i = exp( ln(gamma_i) )

gamma_i mesure le degré de non-idéalité du composant i :
 - gamma_i = 1  -> comportement idéal
- gamma_i ≠ 1  -> comportement non idéal
"""
    ln_gamma1 = ln_gamma1_comb + ln_gamma1_res
    ln_gamma2 = ln_gamma2_comb + ln_gamma2_res
     On revient aux gamma (γ_i = exp(ln γ_i))

    gamma1 = np.exp(ln_gamma1)
    gamma2 = np.exp(ln_gamma2)

    return gamma1, gamma2


# =========================================================
# Exemple : Acétone (1) – Chloroforme (2) à 50 °C
# =========================================================

T = 323.15  # K (50 °C)

# Paramètres structurels
r1, q1 = 2.574, 2.336   # Acétone
r2, q2 = 2.870, 2.410   # Chloroforme
#Paramètres structurels (r, q) : viennent des tables UNIQUAC (comme ton tableau)
# r = paramètre de volume, q = paramètre de surface (section 3.2 du cours)

# Paramètres d’énergie (K)
a12 = -52.39
a21 = 340.35
#Paramètres d’énergie (a12, a21) : liés aux interactions énergétiques (Eq 17)

# Plage de compositions
x1_range = np.linspace(0.001, 0.999, 100)
#Plage de compositions (évite 0 et 1 pour stabilité numérique)

gamma1_vals, gamma2_vals = uniquac_binary
    x1_range, T, r1, r2, q1, q2, a12, a21
#Calcul des gammas selon UNIQUAC 


# =========================================================
# Affichage des résultats
# =========================================================
print("Résultats UNIQUAC pour Acétone(1)-Chloroforme(2) à T = 50 °C")
print("=" * 60)
print(f"{'x_acetone':<12} {'gamma_acetone':<15} {'gamma_chloro':<15}")
print("=" * 60)

for i in [0, 24, 49, 74, 99]:
    print(f"{x1_range[i]:<12.3f} {gamma1_vals[i]:<15.4f} {gamma2_vals[i]:<15.4f}")

# =========================================================
# Vérification de Gibbs–Duhem
# =========================================================
area1 = simpson(np.log(gamma1_vals) * x1_range, x1_range)
area2 = simpson(np.log(gamma2_vals) * (1 - x1_range), x1_range)

print("\nVérification Gibbs–Duhem :")
print(f"Aire ln(gamma1) : {area1:.6f}")
print(f"Aire ln(gamma2) : {area2:.6f}")
print(f"Différence : {abs(area1 - area2):.6f} (≈ 0 attendu)")
"""
La relation de Gibbs–Duhem est une loi de la thermodynamique
 qui impose une relation entre les coefficients d’activité
dans un mélange.

 Elle signifie que les coefficients d’activité γ1 et γ2
 ne sont pas indépendants : si l’un varie, l’autre doit varier aussi.

 Cette vérification permet de s’assurer que le modèle utilisé
(UNIQUAC ou NRTL) respecte les lois thermodynamiques.

Si la différence obtenue est proche de zéro, alors
 le modèle est considéré comme cohérent physiquement.
"""
# =========================================================
# Graphiques
# =========================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Coefficients d’activité
ax1.plot(x1_range, gamma1_vals, 'b-', linewidth=2, label='γ1 (Acétone)')
ax1.plot(x1_range, gamma2_vals, 'r-', linewidth=2, label='γ2 (Chloroforme)')
ax1.axhline(y=1, color='k', linestyle='--', alpha=0.3)
ax1.set_xlabel('Fraction molaire acétone x1')
ax1.set_ylabel("Coefficient d’activité γ")
ax1.set_title('UNIQUAC – Coefficients d’activité')
ax1.legend()
ax1.grid(True, alpha=0.3)
"""
Ce graphique représente l’évolution des coefficients d’activité
en fonction de la composition du mélange.

Rôle physique :
- γ_i = 1  : comportement idéal
- γ_i ≠ 1  : comportement non idéal

L’écart de γ_i par rapport à 1 permet de visualiser la non-idéalité
du système et l’intensité des interactions entre les constituants.

Les pics indiquent des interactions énergétiques défavorables,
tandis que les creux indiquent des interactions favorables.
"""
# Énergie de Gibbs excédentaire
"""
L’énergie de Gibbs excédentaire est une mesure globale
de la non-idéalité du mélange.
- G^E = 0  : mélange idéal
- G^E ≠ 0  : mélange non idéal

Plus |G^E| est grand, plus les interactions moléculaires
sont importantes dans le système.
"""
GE_RT = x1_range * (1 - x1_range) * (
    np.log(gamma1_vals) + np.log(gamma2_vals)
)
ax2.plot(x1_range, GE_RT, 'g-', linewidth=2)
ax2.axhline(y=0, color='k', linestyle='--', alpha=0.3)
ax2.set_xlabel('Fraction molaire acétone x1')
ax2.set_ylabel('G^E / RT')
ax2.set_title("Énergie de Gibbs excédentaire")
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("uniquac_acetone_chloroforme.png", dpi=300, bbox_inches='tight')
plt.show()
