(sec-financial-model)=

# Financial model

## Transmission channels of risk

Vulnerability models were described in {numref}`sec-acute-vulnerability` as a means to calculate for a portfolio of
assets, the damage, disruption to revenue generation or impact on costs, from different hazards. The damage is given as
a fraction of the total insurable value (TIV) of the asset. The disruption is given as a fraction of the revenue
generation that is attributable to the asset. How the resulting probability distributions of impact are then used in a
financial model depends on the intent of the analysis. Before describing the financial model, it is helpful to give an
overview of the different use cases for physical risk models and the different financial products that these can be
applied to.

Considering physical risks to lenders such as Banks, a number of activities, corresponding to different financial
products can be identified:

- Residential real estate
- Commercial real estate
- Project finance
- Small and medium-sized business / business banking
- Large corporates
- Investment management / own operations
- Financial institutions, sovereigns, and trading book

For each of these, different risk analyses may be needed, representing different use-cases. These use-cases can be
split into: *exposure-based*, for example credit granting process/origination and collateral (re-)evaluation;
*portfolio-based*, for example portfolio/sectoral analyses, definition/monitoring of risk appetite, Pillar III
reporting; and *scenario-based*, for example regulatory stress testing, ICAAP and other scenario analyses.

The modelling approach taken for each use case may differ; exposure-based analyses may take into account the specific
characteristics of an asset and its vulnerability to different hazards, whereas portfolio-based analyses may take a more
aggregated approach.

For each activity, a financial model is based on the transmission channel of risk:

- Devaluation of collateral,
  - market driven: devaluation of collateral, giving rise to higher loss given default (LGD), as a result of a
    climate-related change in the market value of (undamaged) assets, or
  - from asset impairment: devaluation of collateral, as a result of damage sustained to the asset and/or degradation
    of its surroundings.
- Deterioration of the client financial strength, for
  - companies: deterioration of financial strength from impact on cashflows resulting in a change in the client
    probability of default (PD), or
  - individuals: deterioration of financial strength from an individual's income and outgoings.
- Devaluation of an owned asset,
  - market driven: devaluation, causing direct loss, as a result of climate-related change in the market value of
    (undamaged) assets, or
  - from asset impairment: devaluation, causing direct loss, as a result of damage sustained to the asset and/or
    degradation of its surroundings.

We take two examples, which are illustrative of a wide range of cases:

**Commercial real estate lending.** Devaluation of the loan collateral, which is to say the commercial real estate
property, market driven, can occur if investors reassess the valuation of exposed and vulnerable properties on the basis
of increase in damage-related costs, and/or lower utility. For insured assets, this reassessment may include risk of
insurance becoming unaffordable or unavailable. This revaluation may occur in the absence of any damage to the asset
itself, although can be associated with an event (e.g. increased incidence of wildfires in the vicinity).

**Small and medium-sized business lending.** Client financial strength can deteriorate from impact on cashflows related
to the restoration of damaged assets, loss of revenue, or increase in costs. Loss of revenue or increase in costs can be
from direct impacts (scope A), from withdrawal of infrastructure services (scope B) or from impact on the value chain
(scope C). For example, a restaurant may be damaged by a flood and require capital expenditure to restore the asset. The
restaurant may also lose revenue during the restoration period or, for example, if the local road network is damaged.
Finally, the restaurant may be affected by impacts on its supply chain or changes in customer behaviour.

*Scenario-based analyses*, of which stress tests are an example, make use of climate-related shocks in order to assess
financial impact. Stress tests may make use of narrative scenarios or may take the approach of simulating large number
of extreme but plausible events in order to identify a worst-case which is *a priori* unknown. Indeed the two approaches
may be combined, assessing the impact of a severe acute event coupled with other aggravating factors.

## Climate risk measures and importance of change

Climate risk models generally differ from catastrophe models in more than their use of climate-conditioned and
projected hazard models. In particular, physical climate risk arises from *changes* in climate.

One important question for financial institutions is how changes in climate can affect the credit risk of market
participants. Two main channels by which this can occur:

1. changes in the value of assets that are collateral for loans;
2. changes in the probability of damage to assets or disruption to revenue generation of institutions' counterparties
   which can lead to changes in financial health.

The first of these is likely to manifest in a change of loss given default (LGD) and the second in a change of
probability of default (PD).

We take as an example of the first case a real estate asset that is collateral for a loan. The hypothetical asset is
exposed to both tropical cyclone and flood hazards today, however it is covered by an insurance policy and its current
valuation takes into account both historical occurrence of hazards and the policy details. Risk managers concerned with
climate risk are likely to be interested in potential changes in value of the asset over the full term of the loan:

1. if acute events become more frequent and severe, assets may become more expensive to insure and less
   desirable[^desirable] *(citation to be added)*, which can decrease the asset value;
2. if an extremely severe and widespread event occurs, default may lead to a distressed sale and/or the full insurance
   payout may not be made.

For operational monitoring, it is therefore likely to be the change in frequency of events and the change in
probability of extremely severe events that is particularly of interest; these are the risk drivers.

**Definition of measures.** For a portfolio, distributions of annual impacts, typically damage and disruption, can be
aggregated and converted into distributions of change in portfolio value in a given reporting currency. Measures
describing the loss of value are:

1. Aggregate Exceedance Probability (AEP): the probability that in a given year the aggregated losses of a portfolio will
   exceed a certain value.
2. Average Annual Loss (AAL): the mean value of the aggregated losses of a portfolio in a given year.

From the argument above, a change in AEP for moderate and severe loss cases can be a useful indicator of risk. The
change is from historical baseline to a climate-conditioned projection.

## Incorporating physical risk into models of credit risk

This section gives a brief introduction to the incorporation of physical climate risk into credit risk models. Credit
models come in a variety of forms and financial institutions often have pre-existing models; the aim of this section is
therefore to identify the requirements of physical risk models that allow climate risk factors to be incorporated rather
than to define an end-to-end approach.

Taking the first case of changes in the value of assets that are collateral for loans, it is necessary to model how
climate change can affect the value of assets and hence LGD. This can be done in several ways. One can take a *hedonic
pricing* approach, and model the changes in value from external factors such as likelihood of a flood. Alternatively
one can attempt to set a fair price for the additional hazard exposure by estimating the cost of mitigation, either
adapting a property or insuring it. It is worth noting that in either approach significant assumptions are required. It
may be argued that such calculations are therefore more appropriate for stress tests or to give a bounding calculation
intended to estimate provisions, rather than as an adjustment to LGD in existing credit models.

:::{admonition} To do
:class: warning
Add hedonic pricing refs, e.g. Kousky.
:::

In the second case, the focus is on how climate change impacts the financial health of counterparties. Impacts can take
the form of damage to assets. Restoring assets to their original condition may require capital expenditure, depending on
mitigating factors such as the presence of insurance. Asset restoration may also lead to downtime and loss of revenue.
Other impacts of climate change affect revenue generation directly, for example heat-related loss of productivity. The
net effect of the impacts can be an increase in debt and decrease in equity of a counterparty with potential impact on
PD.

The aggregate amount required to restore assets and aggregate loss of revenue are therefore likely to be important.
Integrating these into credit models can be done in several ways. Some types of credit model are based on sets of
financial ratios, e.g. debt to equity; here it might be appropriate to shock the ratios based on the physical risk model
outputs *(references for financial-ratio-based approaches to be added)*. A class of credit risk models called
'structural models' are also of interest. For medium and large cap firms, a credit default event typically occurs when a
firm is not able to meet its debt servicing obligations and it may be assumed that a default event occurs for a firm
when its assets are sufficiently low compared to its liabilities. A number of different structural models exist which
make various assumptions about how a firm's assets change over time, how its capital is structured and the nature of
its debt.

The earliest structural model was described by Merton in 1974 {cite}`Merton:1974` based on an extremely simple debt
structure. Black and Cox {cite}`BlackCox:1976` introduced an important refinement to the Merton model in 1976. Practical
implementations were subsequently created as a result of this foundational work. A notable one of these is the 'KMV'
model, named after Kealhofer, McQuown and Vasicek, now owned by Moody's Investors Service, Inc. Such credit models
provide a mathematical framework for incorporating physical risk {cite}`KenyonEtAl:2021` and are a likely candidate
for an illustrative end-to-end approach.

[^desirable]: For example, to a resident of a house subject to regular flooding.
