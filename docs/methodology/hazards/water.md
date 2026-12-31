# Water-related risks

## Hazard models

Water-related risks are modelled as chronic using some indicators implemented by the World Resources Institute (WRI)
Aqueduct 4.0 {cite}`KuzmaEtAl:2023`:

- Water demand is the maximum potential water required to meet sectoral demands (domestic, industrial, irrigation and
  livestock).
- Water supply is the available blue water, that is, the total amount of renewable freshwater available to a sub-basin
  with upstream consumption removed.
- Water stress is an indicator of competition for water resources defined as the ratio of water demand by human society
  divided by available blue water.
- Water depletion is the ratio of total water consumption divided by available renewable water supplies. Total water
  consumption includes domestic, industrial, irrigation and livestock consumptive uses. Available renewable water
  supplies include the impact of upstream consumptive water users and large dams on downstream water availability.

## Vulnerability models

### Thermal power generating assets

In high water-stress areas, decreased water availability, caused either by reduced runoff or increased
demand/competition, can result in reduction in permitted water withdrawals and/or more stringent water efficiency
regulations in the future. The water stress module described in {cite}`LuoEtAl:2021,luo2023framework` is implemented in
the *physrisk* library. The inputs are:

- The indicator for water stress in a climate-conditioned projection at the geolocation of the generation unit. A
  catchment with Water Stress (WS) higher than 40% is considered highly water stressed and prone to water-stressed
  induced efficiency reductions impacting wet-cooled plants. In this vulnerability model, a steam turbine with a
  once-through or recirculating cooling system experiences generation losses when Water Stress exceeds 40%. From its
  mean provided as an input, Water Stress is assumed to follow a shifted uniform probability distribution

  $$
  \text{WS}\sim\left(\text{water demand indicator}\right)_{\text{climate-conditioned projection}}-0.5+\mathcal{U}\left(0,1\right)
  $$

  so that

  $$
  \mathbb{P}\left(\text{WS}>0.4\right)=\max\left(0,\min\left(0.1+
  \left(\text{water demand indicator}\right)_{\text{climate-conditioned projection}},1\right)\right)
  $$
- The indicator for water demand in both a climate-conditioned projection and a baseline scenario at the geolocation of
  the generation unit. It allows to calculate the Supply Reduction Rate (SRR) corresponding to the relative change of
  the future blue water availability from baseline

  $$
  \text{SRR}=\displaystyle\frac{\left(\text{water demand indicator}\right)_{\text{climate-conditioned projection}}}
  {\left(\text{water demand indicator}\right)_{\text{baseline}}}-1
  $$
- The disruption curve estimating the number of stranded days in a year from the supply reduction rate due to a limited
  cooling water budget. It depends on the cooling technology (once-through or recirculating) of the steam turbine. The
  maximum number of inoperable days interpolated for a given SRR across potential disruption curves is chosen when
  turbine and/or cooling system is not provided as an asset archetype.

The output is a discrete disruption probability curve due to water-related risks. It provides the probability in a
future projection that the operations of the generation unit are disrupted for a given period expressed as a year
fraction.
