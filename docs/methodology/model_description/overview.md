(sec-model-overview)=

# Overview

A high-level view of the physical risk modelling framework is shown in {numref}`fig-top-level-view`.

Data sets of *hazard indicators*[^hazard-indicator] are obtained from a variety of sources. For modelling acute hazards,
datasets typically comprise probability distributions of events such as inundations, periods of drought or periods of
high wind. These data sets might, for example, specify the annual probability of occurrence of an event (e.g. wind
storm) of a certain intensity (e.g. maximum gust wind speed) for some specified year in the future. An important class of
such data sets are the *hazard maps*, described later in this section.

*Vulnerability models* are applied to different types of asset and different types of hazard. A vulnerability model will
use information about an asset, typically its geolocation, type and relevant characteristics, and will source hazard
indicator data from one or more *hazard models*. The vulnerability model will construct from these inputs an *impact
distribution*, a probability distribution describing the potential impacts on the asset.

In the case of acute hazards, in order to derive the impact distribution vulnerability models will typically construct
both:

- Hazard event distributions: probability distributions of events that impact the assets *at their locations*, derived
  from hazard data sets,
- Vulnerability distributions: conditional probability distributions of the impacts on the assets of events of given
  intensity.

The vulnerability model uses these quantities to derive distributions of impact for each asset. An impact might be, for
example, damage to the asset, expressed as a fraction of the asset value. The financial risk model calculates financial
measures from impact distributions.

Within the OS-C modelling framework, models are interchangeable and allow forms of composition. That is, different
choices of vulnerability model may be used for a particular asset and a vulnerability model may use different hazard
data sets for its calculation. The intention is to allow a risk calculation to be built from an ecosystem of hazard and
vulnerability models according to the requirements of the model owner.

```{figure} ../images/top_level_view.svg
:name: fig-top-level-view
:width: 100%

Physical risk model components.
```

(sec-hazard-model)=

## Hazard model

As described above, one or more hazard models are used to provide the hazard indicators required by vulnerability
models. Vulnerability models request information from hazard models based on location and spatial extent of the assets.

Hazard indicator data sets are available from a number of sources both publicly-available and proprietary. A recent
paper {cite}`BavandiEtAl:2022` provides a review of sources of the *'forward-looking climate-conditioned hazard data
sets'*, as the authors describe the data, that are required by the methodology presented in this document.
{cite}`RichtersEtAl:2022` provides technical information on the data sets provided by the Network for Greening the
Financial System (NGFS) scenarios and provides a useful introduction to scenarios and in particular Representative
Concentration Pathways (RCPs) and Shared Socioeconomic Pathways (SSPs) as well as the Coupled Model Intercomparison
Project (CMIP) of global climate models data sets. {term}`CMIP` data sets are very often key inputs into the derivation
of forward-looking climate-conditioned hazard indicators.

Subsequent sections include details of both vulnerability models and sources of hazard indicator data sets for each
type of hazard.

[^hazard-indicator]: A hazard indicator is a measure used to quantify a hazard.
