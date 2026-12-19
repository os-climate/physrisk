# Drought

## Hazard models

Drought, a significant global natural hazard, leads to substantial economic, environmental, and human distress.
Numerous indices have been developed to measure drought intensity. In this framework, standard precipitation
evapotranspiration index (SPEI) is used to assess meteorological drought. SPEI is a multi-scalar index designed to take
into account both precipitation and potential evapotranspiration as detailed in
{cite}`vicente2010multiscalar,begueria2014standardized`. Based on this index, drought is modelled as a chronic risk
using the number of months per year that the Standardised Precipitation-Evapotranspiration Index (SPEI) calculated on a
specific timescale (3 or 12 months) is below a given threshold.

The SPEI is computed using temperature and precipitation from General Circulation Models under various Representative
Concentration Pathways (e.g., RCP 8.5). Potential evapotranspiration (PET) is estimated from surface daily temperature
according to {cite}`tanguy2018historical` using xclim: Climate services library. For the scope of this methodology,
12-month Standardized Precipitation-Evapotranspiration Index (SPEI) has been considered following
{cite}`marzi2021assessing,arias2020impacts,inform2022climate`. The SPEI at each grid point is calculated for calibration
period of (1985 - 2015) and projected on (2015 - 2100) period using xclim: Climate services library.

In literature, SPEI below -1.5 is often considered as severe and extreme drought {cite}`smirnov2016relative`, in this
framework, the drought index is measured as number of months per year where the 12-month rolling average of SPEI is
below set of thresholds ranging from -3.6 to 0 following {cite}`LuoEtAl:2021`. Eventually, the drought index at each
grid point is calculated for periods of 2005 (1995-2015), 2030 (2020-2040), 2040 (2030-2050), 2050 (2040-2060), and 2080
(2070-2090) averaged over 20 years.

## Vulnerability models

### Thermal power generation projects

Water levels in rivers and/or reservoirs are low during droughts. Wet-cooled plants might lose access to cooling water
or not have sufficient flow rates for cooling effect. The drought module described in
{cite}`LuoEtAl:2021,luo2023framework` is implemented in the *physrisk* library. It excludes temperature effects which
are taken into account in a separate module. The inputs are:

- The number of months per year that the 12-month rolling average of SPEI at the geolocation of the generation unit is
  below a discrete set of thresholds ranging from $-3.6$ to $0$. An alternative hazard indicator provides only the
  number of months per year that the 3-month rolling average of SPEI is below $-2$. When relying on this alternative
  hazard indicator, we assume that the number of months per year that the 3-month rolling average of SPEI is below a
  threshold $x$ lower than $-2$ satisfies

  $$
  \left(\text{estimated }\#\text{months/year with 3-month SPEI} < -2\right)
  \left(\frac{\Phi_{\mathcal{N}\left(0,1\right)}\left(x\right)}{\Phi_{\mathcal{N}\left(0,1\right)}\left(-2\right)}\right)
  $$

  given the cumulative distribution function $\Phi_{\mathcal{N}\left(0,1\right)}$ of a standard normal random variable
  $\mathcal{N}\left(0,1\right)$.
- The SPEI-disruption curve estimating the fraction of inoperable capacity with respect to the 12-month rolling average
  of SPEI. It applies to once-through or recirculating steam turbine. The largest inoperable capacity ratio interpolated
  for a given SPEI threshold across potential disruption curves is chosen when turbine and/or cooling system is not
  provided as an asset archetype.

The output is a discrete disruption probability curve due to drought risks. It provides the probability in a future
projection that the operations of the generation unit are disrupted for a given period expressed as a year fraction.
