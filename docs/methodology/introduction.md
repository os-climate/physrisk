(sec-introduction)=
# Introduction

The changing climate introduces new risks. These can be grouped into:

1. Physical risks – risks arising from the physical effects of climate change,
2. Transition risks – risks arising from the transition to a low-carbon economy,
3. Liability risks – considered a third by some {cite}`WoetzelEtAl:2020`, these are the risks arising when those
   affected by anthropogenic climate change seek compensation.

The methodology presented in this document concerns the assessment of physical risk. Physical risk comes from changes
in climate *{term}`hazards <hazard>`*. A hazard is the potential occurrence of a climate-related physical phenomenon
that can impact human and ecological systems {cite}`ReisingerEtAl:2020,WoetzelEtAl:2020,MitchellEtAl:2017`. More
precisely, the impact may be loss of life, injury, or other health impact, as well as damage and loss to property,
infrastructure, livelihoods, service provision, ecosystems, and environmental resources (see Annex II of
{cite}`ipcc2022climate`). Hazards can be divided into *{term}`acute hazards <acute hazard>`* and
*{term}`chronic hazards <chronic hazard>`*. An acute hazard is the potential occurrence of an *event*, for example a
heat wave, inundation (flood) or hurricane. A chronic hazard is the potential occurrence of a trend in climate
parameters such as an increase in average temperature, sea-level or water stress indices.

The authors of {cite}`RangerEtAl:2022` argue that sudden acute events are the most likely to generate *'material shocks
to the financial sector in the near-term'* and note that techniques to generate probabilistic scenarios to inform
financial decision making is well-developed in the insurance industry. This is taken as a guiding principle, that a
methodology for the measurement of physical climate risk should be adapted from the techniques developed by catastrophe
modellers. The authors also note that *'the financial risks from physical climate shocks cannot be approximated by
considering only average annual costs of weather extremes, even on long timescales. Larger, rarer events can cause
significant damage and disruption and have long-lived impacts.'* Another guiding principle is this handling of rare
events.

A model designed to quantify physical risk must take into account: a) hazard likelihood of occurrence b) the damage or
disruption caused c) the consequence of this damage/disruption. Damage/disruption caused by a hazard is determined by
the *vulnerability* of the asset that is exposed[^exposure]. With a focus on financial risk, damage/disruption refers to
damage of financial assets and disruption to business activities. More generally, damage can refer to natural assets
and disruption to populations and ecosystems. As an example, the physical infrastructure of a power generating asset
may be damaged by inundation and its electricity production may be disrupted, leading to a loss in revenue.

We assign explicit names to these three components, a), b) and c) for the financial risk case:

```{eval-rst}
a) Hazard
b) Vulnerability
c) Financial
```

The authors of {cite}`BavandiEtAl:2022` note that, *'historical damage data may be insufficient or even irrelevant for
generating a risk assessment that reflects the current or future risk reality'* and further that *'physical climate
risk assessments now increasingly use data sets that can individually characterize hazard, exposure, and
vulnerability'*. The methodology presented in this document is indeed intended to perform such assessments.

A precise model of the physical risk from a single (localized) asset or business activity must consider a hazard's
likelihood of occurrence *at the asset's locale* (i.e. if the asset is exposed to the hazard) and vulnerability to the
hazard particular to that asset. This requires specific knowledge of the asset. For example a power station that relies
on air-cooling might be disrupted by a period of extremely high air temperature. In addition, an asset may be impacted
through its reliance on other assets; a manufacturing facility may rely on continuity of electricity supply for
example.

Such precise models of physical risk can be complex and may rely on information that is not readily available. For
these reasons, approximations are commonly used, although approximate models still typically include hazard,
vulnerability and financial components {cite}`BertramEtAl:2020,WoetzelEtAl:2020` – even global-scale impact analyses
intended to be used in macroeconomic models.

The purpose of this document is to present the methodology of a framework that is sufficiently generic to be used for a
wide range of physical climate risk models, both precise and approximate as required. The ability to perform precise,
fine-grained calculations is an important requirement therefore. This document serves as a specification for use in
the *physrisk* OS-Climate (OS-C) {cite}`OSC` physical climate risk calculation module.

OS-C aims to provide a platform unconstrained by any one particular methodology choice, but takes inspiration from
natural catastrophe modelling {cite}`MitchellEtAl:2017` and in particular the *Oasis Loss Modelling Framework*
{cite}`OasisLMF` (henceforth *Oasis LMF*), which was designed to accommodate a wide range of catastrophe models and
analyse physical risk in the context of the insurance market. Similarly to *Oasis LMF*, the library adopts a modular
approach. This approach allows the user to change easily a particular modelling method, whilst maintaining the
integration of the components.

In the following, models of hazards, vulnerability and financial impact are discussed in more detail. In a later
section these are presented more formally.

**Hazard.** As noted above, hazard models come in two varieties: models of acute hazards – events – and models of
chronic hazards – long-term shifts in climate parameters. In climate risk events are *climate-conditioned*: based not
just on historical events but also future projections under different assumptions.

A. *Acute hazard models.*

   Acute hazard models may be *event-based* or *return-period-based*. *Event-based hazard models* are models of
   individual events and are common in natural catastrophe modelling. Typically, for a large number of events, a model
   provides spatial distributions (i.e. a map) of the probabilities of occurrence of different event intensities. These
   distributions are sometimes called 'hazard footprints' {cite}`OasisFinancialModule` or 'hazard maps'. As an example,
   in the case of inundation, the hazard footprint would provide for different locations the probability of occurrence
   of different inundation depths – associated with one particular inundation event.

   Event-based hazard models are important when the *correlation* of hazards to which assets are exposed is material to
   the analysis being performed. For example, if one house on a street is exposed to an inundation it is likely that
   the house two doors down will also be exposed. This is captured by event-based hazard models: both houses might well
   appear in the same hazard footprint. The models are therefore important in reinsurance risk calculations, say, where
   the ability to calculate accurately 'worst-case' losses is highly desirable.

   *Return-period-based hazard models*, in contrast, provide at each location a curve of return-periods and
   corresponding intensities of an acute hazard. For example an inundation model may specify that at a certain latitude
   and longitude an inundation event with a depth of 50 cm will occur with a return period of 100 years, 70 cm with a
   return period of 200 years and so on[^inundation-rps]. Such a return-period map provides no correlation information.

   Return-period-based approaches offer a significant computational advantage at the expense of the missing
   correlation information. Appropriate use-cases are:

   - when correlation of hazards is not relevant to the calculation, for example when modelling a single asset, or for
     certain calculations, such as annual average ground-up loss[^marginal], or
   - when it is satisfactory to model correlation using a heuristic approach (e.g. when obtaining a rough estimate
     based on 0% or 100% correlation or some estimated average spatial correlation). This may be used in cases where it
     is desirable to separate low-risk from high risk lending portfolios for example.

B. *Chronic hazards.*

   As discussed above, acute hazard models provide probability distributions for future events. In contrast chronic
   hazard models provide climate parameters only. The models are therefore non-probabilistic for a given scenario. For
   example, a model of average surface temperature would provide values for different latitudes and longitudes under a
   particular climate scenario (e.g. particular social-economic and representative concentration pathway). *Under this
   particular scenario*, the assumption is that the climate parameter is certain to take the value.

Hazard likelihood of occurrence is generally scenario-based {cite}`BertramEtAl:2020`. That is, hazards are modelled in a
historical baseline and then again assuming a particular climate scenario.

**Vulnerability.** The vulnerability component measures the potential impact of a catastrophic event on an asset. One
very important feature of the methodological approach is that like acute hazard models *vulnerability models are
probabilistic*. This is because:

- The damage or disruption to an asset caused by some precisely known event (e.g. flood of known intensity) may not
  itself be precisely known or knowable. That is, there is an *aleatory uncertainty* {cite}`MitchellEtAl:2017`.
- In many cases the properties of the asset sufficient to ascertain its vulnerability are, although in principle
  knowable, unknown. That is there is an *epistemic uncertainty* {cite}`MitchellEtAl:2017`.

Both these sources of uncertainty may be material to the calculation in hand and neglecting these is a potential source
of model risk[^model-risk]. In many climate risk calculations, epistemic uncertainty is particularly important: the
vulnerability of assets in some portfolios may be uncertain but this does not prevent, say, the estimation of a likely
upper bound to damage or disruption. Such a bound may be wrong however, if one does not allow for the possibility that
the asset's nature is such that it may be significantly more vulnerable than some average level.

At time of writing, physical risk calculations may make use of 'bulk-assessment' approaches where accurate asset
vulnerability information is unavailable and approximations are therefore required. The modelling framework aims to
accommodate bulk-assessment-type models as well as approaches capable of modelling vulnerability more precisely, the
assumption being that there is potentially great value in the results obtained from very simple models, as long as the
model uncertainty is properly-quantified. The aim is to be able to accommodate both simple and complex models in
combination.

**Financial.** Finally, the financial component is concerned with translating a probability distribution of asset
damage/disruption to a loss of profitability for a company, or a loss of value for a lender, insurer, equity
stakeholder etc. Clearly, the models used in the Financial module answer questions specific to a certain user: is the
ultimate objective that of measuring the physical risk for the company or for one of the asset's insurer? Depending on
the answer to that question, a different financial model might be needed.

One important feature of financial models is the role played by insurance. For example, for a lender, what is the
impact of climate change on the level of risk of a commercial real estate portfolio? An increase in the frequency and
severity of acute hazards may affect the value of the loan collateral but this can depend strongly on whether
damage/disruption is covered by insurance and premiums remain low for example.

**Design goal.** The design goal of the *physrisk* library is to facilitate the analysis of physical risk from a variety
of perspectives. There is no specific market (e.g. insurance market) in mind; the intent is to be sufficiently general
to allow any stakeholder to analyse their physical risks. In addition, the framework should introduce as few
constraints as possible: the clear hypothesis is that modules are dependent from one another only through their
potential input-output relationships. Other than that, the intent is to allow users to have a flexible access to a wide
choice of models within each module: the models are only required to have a predictable external behaviour, while the
details of the internal workings can be defined with flexibility.

A number of teams have developed models and tools that tackle one specific aspect of the problem. However, it is not
currently easy to seamlessly integrate models which operate in different areas to produce an end to end physical risk
analysis, or to experiment with different approaches.

[^exposure]: *Exposure* of an asset to a hazard is defined after {cite}`MaskreyEtAl:2011`; for most purposes this is
    determined by asset location.

[^inundation-rps]: For inundation models, 10 return periods for each location may be specified.

[^marginal]: For calculation of certain measures only marginal probability of occurrence of a hazard at a given location
    is relevant. This is discussed in more detail later, but may be true for certain average measures; for measures of
    tail-risk, in contrast, joint probability is needed for the calculation.

[^model-risk]: We define model risk to be the risk that the model outputs lead to poor management information or cause
    bad decisions to be made. Note that model risk is *not* the risk that a model is wrong: all models are in some sense
    'wrong', although some may be useful.
