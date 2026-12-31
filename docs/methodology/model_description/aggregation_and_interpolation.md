# Aggregation and spatial interpolation

(sec-aggregation-of-impacts)=

## Aggregation of impacts

For impacts of the same type, $b$, arising from different events, it is assumed that the impacts are additive, up to a
ceiling value[^additive]. If the annual impacts from events with index 1 and 2 are represented by random variables,
$Y^{(1,b)}$, $Y^{(2,b)}$ then $Y^{(\text{tot}, b)} = Y^{(1,b)} + Y^{(2,b)}$.

If the random variables are uncorrelated, then the aggregated effective impact distribution is given by the
convolution:

$$
y^{(\text{tot}, b)}(r) = \int^{\infty}_{-\infty} y^{(1, b)}(t)\, y^{(2, b)}(r - t)\, dt
$$ (eq-sampling)

:::{admonition} To do
:class: warning
Add version with discrete binned data.
:::

(sec-spatial-interpolation)=
## Hazard indicators spatial interpolation

Two dimensional geospatial raster data is typically either 'pixel-is-area' or 'pixel-is-point'. As the name suggests,
for pixel-is-area data the pixel value is thought of as filling an area. For pixel-is-point the values are a grid of
points. Hazard indicator data sets are generally pixel-is-area. In this case, a raster grid space is defined with $i$ as
the spatial $x$ and $j$ as the spatial $y$ coordinate. A point in the space is given by $(i, j)$ with $i$ increasing to
the right and $j$ increasing downwards. The top left of the image is at point $(0, 0)$ and the bottom right corner of
the top left pixel is at point $(1, 1)$. The bottom right of the image is at $(n, m)$. The centre of the top left pixel
is at point $(0.5, 0.5)$.

The usual convention for coordinates (e.g. Python's *xarray*) is that the positions of the *centres* of the pixels are
provided. For example the spatial $x$ coordinates are the transformed values of points in raster space with
$i \in \{ 0.5, 1.5, \dots, n - 0.5 \}$.

For pixel-is-area data, 'floor' interpolation typically means that the value of the pixel containing the point is
returned. For example, the top left pixel value is returned for any point such that $0 \le i < 1$ and $0 \le j < 1$.
For 'bilinear' interpolation the pixel value is taken to be located at the centre of each pixel. This is shown in
{numref}`fig-interp-pixel-is-area`. Note that the use of pixel centres makes the algorithm for bilinear interpolation
different to that of pixel-is-point data.

```{figure} ../images/interp_pixel_is_area.svg
:name: fig-interp-pixel-is-area
:width: 70%

Points used for interpolation under the pixel-is-area convention. The cross marks the asset location in question and
the squares are the centres of the four pixels that contribute to the hazard indicator value if using bilinear
interpolation.
```

[^additive]: This approximation is only strictly valid for sufficiently small impacts; consider the contrived example of
    0.8 fractional damage that occurs from both flood and high wind in the same year.
