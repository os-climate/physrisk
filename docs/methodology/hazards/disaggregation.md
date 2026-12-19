# Disaggregation data sets

Where asset locations are unknown, the vulnerability of those assets to climate hazards may still be modelled by using
aggregate exposure information. For example, the total value of a portfolio of assets may be known as well as the region
containing those assets, even if the individual locations are unknown. The total asset value can be *disaggregated*
using a (two dimension) probability distribution of the asset locations.

For high resolution hazards such as flood and wildfire, two possible approaches are:

- Sample a number of point locations from the distribution of asset locations.
- Split the region into grid cells and integrate over the cells.

The latter is challenging in case of high resolution hazards, although techniques do exist to reduce the number of grid
cells – i.e. to use a resolution lower than the resolution of the original hazard indicator data set (in cases where
that may be impractical). For example, distributions of grid cell fractions experiencing hazard intensities of different
magnitudes can be derived.

In this section however, we focus more on the former approach. Essentially, this is the sampling of a proxy portfolio
which is used to disaggregate the total asset value and has the advantage that the proxy portfolios can be treated in
the same way as known asset portfolios.

## Sampling from two dimensional data sets

The probability density of the asset locations is given by $f_{X, Y}(x, y)$ where $x$ and $y$ are spatial co-ordinates.
The fraction of the exposure measure (e.g. asset total value) within a particular region is given by:

$$
\iint\limits_{\mathrm{region}} f_{X, Y}(x, y) \, dx \, dy
$$ (eq-disagg-1)

In order to sample $n$ locations from $f_{X, Y}$, the marginal distribution is calculated:

$$
f_X(x) = \int_{y} f_{X, Y}(x, y) \, dy
$$ (eq-disagg-2)

and values $x_k$, $k \in [1..n]$ are sampled from this. For each $k$, $y_k$ is then sampled from the conditional
distribution, $f_{Y|X}(y, x_k)$.

$$
f_{Y|X}(y, x_k) = f_{X, Y}(x_k, y) / f_X(x_k)
$$ (eq-disagg-3)

In both cases, sampling is done by finding the inverse cumulative of the distribution. In the discrete case, say we have
a two dimensional exposure data set $\mathbf{E}$ with elements $E_{i, j}$, $i$ corresponding to the $x$ spatial
dimension and $j$ the $y$ dimension. $\sum_{i,j} E_{i,j} = 1$ by construction. We can define a discrete form of the
cumulative $\int_{-\infty}^{x} f_X(u) \, du$, $F_X(i)$ as:

$$
F_X(i) = \sum_{u = 1}^{i} \sum_{j=1}^{n_j} E_{u, j}
$$ (eq-disagg-4)

The index $i_k$ is then sampled by drawing uniforms $p_k$ from $P \sim \mathcal{U}(0, 1)$ and finding $i_k$, the
largest value of $i$ such that $p_k < F_X(i)$

$$
i_k = \sup \{ i : p_k \le F_X(i) \}
$$ (eq-disagg-5)

The discrete conditional is then calculated:

$$
F_{Y|X}(j, i_k) = \sum_{u = 1}^{j} E_{i_k, u} / \sum_{u = 1}^{n_j} E_{i_k, u}
$$ (eq-disagg-6)

and index $j_k$ is then sampled by drawing another set of uniforms $q_k$:

$$
j_k = \sup \{ j : q_k \le F_{Y|X}(j, i_k) \}
$$ (eq-disagg-7)
