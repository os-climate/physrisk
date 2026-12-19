# Heat

Heat is classified as both a chronic and an acute hazard. For example, increased average temperature in a particular
area can lower average productivity from labour or make the area less desirable as a place to live, lowering real estate
prices. We classify these as risks from chronic hazards. Heat waves are examples of acute hazard events; a period of
particularly high temperature might lead to the complete suspension of industrial activity.

Multiple indexes for quantifying heat hazards have been suggested and multiple approaches for the modelling of acute
events are present in the literature, e.g. {cite}`MazdiyasniEtAl:2019`. Similarly, various methods for modelling the
vulnerability to heat hazards have been suggested. Analyses of heat wave events are commonly based on Global and
Regional Circulation Model (GCM and RCM) outputs {cite}`DosioEtAl:2018`. In {cite}`Christidis:2021` and
{cite}`Christidis:2013` the authors analyse ensembles of CMIP6 simulations with and without anthropogenic forcings in
order to determine if extreme heat events are attributable to (anthropogenic) climate change. Such attribution analysis
is based in part on finding return periods of events (see also {cite}`StottEtAl:2016`). This estimation of return
periods for events is directly applicable to acute hazard models.

In order to support a wide range of hazard and vulnerability models, *physrisk* includes the derivation of heat
statistics from CMIP6 data[^aqueduct-as-is].

## Hazard models

**Chronic hazard models.** As mentioned above, hazard models and vulnerability models are closely coupled.
{cite}`zhang2021costs` describes the 'GZN' (Graff-Zivin and Neidell) and 'WBGT' (Wet-Bulb Globe Temperature
methodology) methods. The statistics required for these methods are derived using bias-corrected and down-scaled data
sets. There are multiple sources of data suitable for the estimation of the required statistics, notably the
NEX-GDDP-NASA set {cite}`thrasher2020nasa`.

Many OS-Climate-generated indicators for chronic heat count the number of days (or weeks) per year over a 20-year period
for which a daily (or weekly) average temperature is above a threshold specified in °C. The average temperatures are
sourced from down-scaled {term}`CMIP` data sets. These chronic heat indicators are available in the *physrisk* library
at a predefined set of thresholds for near-surface temperature, WBGT index and water temperature. This allows to infer a
discrete probability distribution under some climate-conditioned projections as well as a historical baseline.

**Acute hazard models.** Acute hazard modelling approaches are based on calculating return periods of events in a way
analogous to acute inundation models. The calculation of return periods from data sets presents a statistical
challenge, dealt with for example by {cite}`MentaschiEtAl:2016`.

## Vulnerability models

### Thermal power generation projects

#### Air temperature

Air temperature primarily affects the generation efficiency of gas turbines and cooling efficiency of air-cooling
systems. The air temperature module described in {cite}`LuoEtAl:2021,luo2023framework` is implemented in the
*physrisk* library. The inputs are:

- The number of days per year that the daily average air temperature at the geolocation of the generation unit is above
  a discrete set of thresholds ranging from 25 °C to 55 °C. It allows to derive:
  - a discrete exceedance probability curve for air temperature in a climate-conditioned projection;
  - a design air temperature (DAT) defined as the 90%-quantile interpolated from the probability curve in a baseline
    scenario. It corresponds to the air temperature at which the unit generates electricity with the designed maximum
    efficiency.
- The disruption curve estimating the number of inoperable days in a year from the number of days per year that the air
  temperature reaches a threshold expressed as a number of degrees above DAT provided that it does not exceed the
  shutdown air temperature (SAT). SAT corresponds to the threshold above which it no longer makes technical or economic
  sense to keep a thermal power plant running. It is set to 50 °C. The disruption curve depends on whether the
  generation technology is gas or steam combined with a dry cooling system. The maximum number of inoperable days
  interpolated for a given 'air temperature above DAT' threshold across potential disruption curves is chosen when
  turbine and/or cooling system is not provided as an asset archetype.

The output is a discrete disruption probability curve due to air temperature risks. It provides the probability in a
future projection that the operations of the generation unit are disrupted for a given period expressed as a year
fraction.

#### Water temperature

Water temperature primarily affects a power plant's cooling efficiency and/or its ability to meet local regulatory
discharge temperature standards. It has no impact on gas turbines or air-cooled units. Additionally, wet-bulb air
temperature (WBGT), determined by the combined conditions of air temperature and relative humidity, affects cooling
efficiency of recirculating cooling towers. The water temperature module described in
{cite}`LuoEtAl:2021,luo2023framework` is implemented in the *physrisk* library. The inputs are:

1. The number of weeks per year that the weekly average water temperature at the geolocation of the generation unit is
   above a discrete set of thresholds ranging from 5 °C to 40 °C. It allows to derive:
   - a discrete exceedance probability curve for water temperature in a climate-conditioned projection;
   - a design water temperature (DWT) defined as the 90%-quantile interpolated from the probability curve in a baseline
     scenario. It corresponds to the water temperature below which a steam turbine with a once-through cooling system
     does not experience generation losses.
2. The number of days per year that the daily average WBGT at the geolocation of the generation unit is above a
   discrete set of thresholds ranging from 5 °C to 60 °C. The 99%-quantile interpolated from the probability curve in a
   baseline scenario corresponds to the WBGT below which a steam turbine with a recirculating cooling system does not
   experience generation losses. The joint distribution of water temperature and WBGT in a climate-conditioned
   projection is estimated using a Gaussian copula with a correlation $\rho$ set to $50\%$ by default. The discrete
   exceedance probability curve for water temperature (WT) knowing that WBGT exceeds the 99%-quantile of the baseline
   scenario (denoted $\text{WBGT}^{99\%}_{\text{baseline}}$) is thus given by:

   $$
   \frac{\Phi_{\rho}\left(\Phi^{-1}_{\mathcal{N}\left(0,1\right)}\left(\#\text{weeks/year WT}>\cdot\right),
   \Phi^{-1}_{\mathcal{N}\left(0,1\right)}\left(\#\text{days/year WBGT}>\text{WBGT}^{99\%}_{\text{baseline}}\right)\right)}
   {\left(\#\text{days/year WBGT}> \text{WBGT}^{99\%}_{\text{baseline}}\right)}
   $$

   with $\Phi_{\rho}$ the cumulative distribution functions of a $\rho$-correlated standard normal random pair. Scaled by
   the probability in a climate-conditioned projection that WBGT exceeds the 99%-quantile of the baseline scenario, it
   replaces the unconditional discrete exceedance probability curve calculated in the first step when the generation
   unit features a steam turbine with a recirculating cooling system. DWT is also capped at 24.7 °C[^dwt-cap].
3. The disruption curve estimating the number of inoperable days in a year from the number of days per year that the
   water temperature reaches a threshold expressed as a number of degrees above DWT. It depends on the cooling
   technology (once-through or recirculating) of the steam turbine. The maximum number of inoperable days interpolated
   for a given 'water temperature above DWT' threshold across potential disruption curves is chosen when turbine and/or
   cooling system is not provided as an asset archetype.
4. The regulatory discharge water limit estimating the number of inoperable days in a year from (intake) water
   temperature. It applies to steam turbine with a once-through cooling system on top of the preceding disruption impact
   using a max-of approach.

The output is a discrete disruption probability curve due to water temperature risks. It provides the probability in a
future projection that the operations of the generation unit are disrupted for a given period expressed as a year
fraction.

### Heat vulnerability model

:::{admonition} To do
:class: warning
Section to be written.
:::

[^aqueduct-as-is]: This is somewhat in contrast to the use of the Aqueduct model of {cite}`WardEtAl:2020` for modelling
    inundation where the complete hazard model is used as-is within *physrisk* – albeit reformatted to handle
    efficiently the access patterns needed for physical risk calculations.

[^dwt-cap]: The intake water temperature equivalent to a 35 °C discharge water temperature given the linear
    approximation:

    $$
    T_{\text{discharge}}=1.0191\times T_{\text{intake}}+9.7951\,^{\circ}\mathrm{C}
    $$
