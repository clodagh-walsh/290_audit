---
layout: default
title: "Measuring Walkability: Manually and with Machine Learning"
---

# Measuring Walkability: Manually and with Machine Learning

Is sidewalk walkability measurement affected by its data collection and analysis methodology? Can these methodologies be used to enhance each other?

<p class="toc"><a href="#motivation">Motivation</a> <a href="#study-area">Study area</a> <a href="#data">Data</a> <a href="#methods">Methods</a> <a href="#results">Results</a> <a href="#limitations">Limitations</a> <a href="#conclusions">Conclusions</a> <a href="#recommendations">Recommendations</a> <a href="#contributions">Contributions</a> <a href="#appendix">Appendix</a></p>

## Motivation

In this course, we learned about the widespread lack of data on sidewalks compared to roads in the United States. Municipal agencies routinely maintain detailed inventories on roadways while leaving sidewalks largely unmapped or out of public view.<sup>[1](#citations)</sup> This data gap carries real equity consequences. Without reliable, openly shared sidewalk data, residents and advocates struggle to hold cities accountable for ADA standards, target repair budgets towards high-need corridors, or build communities less reliant on private cars.<sup>[2](#citations)</sup>

We were also inspired by "slow research"<sup>[3](#citations)</sup> as a way to resist the current pressures of human optimization and automation. Rather than treating data collection purely as a scaling problem to be handed off to algorithms, we wanted to spend time physically moving through neighborhoods, paying attention to what our bodies and eyes register on the ground that remote imagery and machine learning models would overlook.

> Based in two contrasting Oakland neighborhoods, this project seeks to:
>
> 1. build understanding of sidewalk quality in Oakland,
> 2. compare manual and automated data analysis outcomes to inform a blended approach, and
> 3. describe the experience of extensive manual data collection.

### Definitions

To evaluate whether walkability measurement changes across data collection and analysis methods, we must first define what walkability means within this project.

**Walkability:** the sidewalk is connected by curb cuts and crosswalks at intersections and does not have breaks in the pavement that would be difficult for those with limited mobility to pass.

## Study area

To compare sidewalk quality across contrasting urban environments, we selected two distinct Oakland neighborhoods: Chinatown, a dense commercial and transit-served district, and Rockridge, a lower-density, predominantly residential neighborhood. The study area covers 215 audited sidewalk segments, 163 in Chinatown and 52 in Rockridge. Selecting two neighborhoods with markedly different street geometries, land uses, and built-environment characteristics allowed us to test whether field audits, virtual Street View audits, and computer vision models perform consistently across different settings.

![Map of the Chinatown study area: 163 audited sidewalk segments between 6th and 12th Streets and Broadway and Fallon Street, near Lake Merritt and 12th St BART.](images/study_chinatown.jpg) ![Map of the Rockridge study area: 52 audited sidewalk segments between Alcatraz Avenue and Forest Street, Colby Street and College Avenue.](images/study_rockridge.jpg)

*Left: Chinatown, 163 segments, 6th–12th St, Broadway–Fallon St. Right: Rockridge, 52 segments, Alcatraz Ave–Forest St, Colby St–College Ave.*

In Chinatown, the study boundary spans 6th to 12th Street and Broadway to Fallon Street. This area features a tight, uniform rectangular street grid anchored by major pedestrian and transit hubs, including Lake Merritt BART on the eastern edge and 12th Street BART just adjacent to the northern boundary, while bordered to the south by I-880. We defined this boundary using Google Maps' neighborhood outline, which closely matched the lived familiarity of one team member who grew up visiting the neighborhood. Auditing this full core footprint provided a comprehensive proof of concept for mapping a busy, everyday commercial district.

In Rockridge, the study area is bounded by Alcatraz Avenue to Forest Street and Colby Street to College Avenue, featuring a more irregular street pattern cut diagonally by Claremont Avenue and situated adjacent to Rockridge BART. Unlike Chinatown, this footprint does not cover the entire neighborhood. After completing the proof of concept audit in Chinatown, we recognized that physically field-auditing over 150 segments required substantial time and labor. We intentionally narrowed Rockridge to 52 segments that still covered the commercial neighborhood center as well as residential streets.

## Data

We compare three methods of sidewalk quality measurement: field audit, virtual audit, and automated labeling via computer vision.

We completed field and virtual audits using the Pedestrian Environmental Data Scan (PEDS)<sup>[4](#citations)</sup> in October and November 2026. Our scope includes only [Section B](http://www.kellyjclifton.com/PEDS/PEDSInstrument.v.2.pdf) (Pedestrian Facility), which focuses on sidewalk attributes. Virtual audits were completed using Google Street View images, 91% of which are from 2025.

We relied on three open-source computer vision models: Tile2Net,<sup>[5](#citations)</sup> CitySurfaces,<sup>[6](#citations)</sup> and Mapillary.<sup>[7](#citations)</sup>

### Tile2Net

Tile2Net is an open-source, automated mapping tool for pedestrian infrastructure from aerial imagery. The model is trained to detect roads, sidewalks, crosswalks, and footpaths from orthorectified imagery. For this analysis, aerial images are from 2020. The imagery is processed as map tiles at about 0.19 meters per pixel, and four neighboring tiles are stitched together before analysis, which improves accuracy by about 12%.

The model uses an HRNet backbone, which keeps fine detail throughout the network, with an Object-Contextual Representations (OCR) module, which helps each pixel use context from the object it belongs to. It also looks at each image at several scales and learns which scale to rely on for each part of the image. The model was trained on city mapping data from Cambridge, New York City, and Washington, DC, and reached 84.5% mIoU on its test set. Crosswalks were the hardest class to detect at 75.4% IoU, often because the paint had faded.

After detection, Tile2Net converts the results into map polygons, traces the centerline of each sidewalk, and connects crosswalks to nearby sidewalks. The result is a connected pedestrian network that can be used for routing. Trees, shadows, and overhangs can hide sidewalks from above, and the results reflect conditions at the time the images were taken.

### CitySurfaces

The CitySurfaces model was built to classify sidewalk materials, such as concrete, brick, asphalt and granite, from street-level images. It was trained on Google Street View images from New York City and Boston, taken every 5 meters along the street with the camera facing the sidewalks. The model labels each pixel as one of eight paving materials, road, or background. Like Tile2Net, it uses an HRNet backbone with an OCR module and looks at each image at several scales.

The model was built through active learning. It started with Boston images labeled from the city's sidewalk inventory. Over five rounds, the model picked the images it was least certain about, and an expert corrected its predictions. A final round added granite block, cobblestone, and hexagonal pavers. This process reduced correction time from about 25 minutes to 4 minutes per image. The model reached a 90.5% mean Intersection over Union (mIoU) on its evaluation set. Granite was the hardest material to identify because it looks similar to dark or wet concrete.

Each image's results are then assigned to its street segment, which gives every segment a main sidewalk material. When tested on Brooklyn, Chicago, Washington, DC, and Philadelphia, which were not part of its training data, the model still reached between 82.6% and 86.1% mIoU.

### Mapillary

The Mapillary model is an OCRNet-HRNet network trained on the Mapillary Vistas dataset, which includes roughly 25,000 street-level images from six continents, hand-labeled into 65 classes such as road, sidewalk, curb, vegetation and car. The images were taken with phones, tablets, action cameras, and professional cameras, in different weather, seasons, and times of day. This variety helps the model work on images from new cameras and cities. Unlike Tile2Net and CitySurfaces, which look for a few specific features, this model labels everything in a street scene.

The HRNet backbone keeps a high-resolution view of the image throughout the network, so small and thin objects like curbs, poles, and lane lines are not lost. The OCR module is based on the idea that each pixel belongs to an object. The model first finds rough regions for each class, summarizes what each region looks like, and then uses those summaries to help label each pixel. For example, a gray patch next to a curb is easier to identify as sidewalk when the model knows what the rest of the sidewalk in the image looks like.

The model reached about 61% mIoU on the Mapillary Vistas validation set. This is an average across all 65 classes, so large and common classes like road and car score much higher than small or rare ones.

## Methods

### Audits

We completed the first field audit in Chinatown using paper printouts of PEDS Section B and then entered our responses into a spreadsheet. We found this process time consuming and frustrating (the papers were blowing in the wind, and the data entry process was error prone).

After this, we used Claude to create web apps to ease PEDS data collection for field and virtual audits. These apps populated our spreadsheet in real time, which sped up the process and reduced the opportunities for human error. [You can try the audit apps here.](code/apps.html)

For each segment, we had two raters complete both field and virtual audits. Due to our team size, many segments were evaluated by the same rater in the field and virtually. We discuss this more in [Limitations](#limitations). In [Results](#results), we use agreement rates to compare results and make recommendations for method selection.

### Computer vision

Tile2Net runs on publicly available aerial imagery, only requiring a rectangular geographic boundary. The Tile2Net output included more than the stated boundary area, so a secondary bounding box in the web tool defined the actual area.

To run the CitySurfaces model, we needed street-level imagery that was not publicly available. We decided to capture these images ourselves while out in the field, attempting to take pictures every ~15 meters. In Chinatown, we took photos while walking the sidewalks, which differed too much from the type of images the model was trained on, which were taken from cars driving down the road. In Rockridge, we changed our approach to take photos from the road, trying to capture them at consistent intervals and distance from the curb (which is challenging in an urban environment with parked cars and regular traffic). Crucially, for this method to scale, cities would need to invest in labor and technology to take street-level images systematically, ideally on days with street cleaning when sidewalk views are less obstructed.

The CitySurfaces model combined with Mapillary training weights takes in an image and returns the percentage of its pixels that can be classified across trained categories (like sidewalk, vegetation, curb cut, and more). Therefore, we cannot directly compare our audit outcomes with the computer vision output. Additional work is needed to transform the percentages (for example, 2% curb cut) into the counts produced by PEDS. Still, we make high-level recommendations below on fields we believe the models perform well on compared to field and virtual audits.

## Results

### The field experience

We initially chose to collect data in the field believing that walking the sidewalks ourselves would produce a reliable ground truth dataset and be more accurate than automated models or virtual reviews of older imagery. However, across ~30 hours of fieldwork, the process proved both physically tiring and unexpectedly ambiguous. Keeping track of exact segment boundaries in real time was frequently disorienting, and scoring qualitative fields raised constant judgement calls across all auditors, such as what separates "good" from "fair" path/sidewalk quality, resulting in inconsistencies even within the same rater. The process was so unpleasant that after a few hours, we all just wanted to be done, which may impact the quality of our ratings.

At the same time, following a structured protocol forced us to notice subtle details we normally walk past, like minor pavement cracking, slope changes, and missing tactile cues, and made us more aware that our own perspectives as able-bodied auditors shape how we judge barriers that significantly affect wheelchair users or pedestrians with low vision.

### The virtual experience

The virtual Google Street View audit amplified that same subjectivity while introducing major visibility limitations. Interpreting static, two-dimensional imagery remotely depends heavily on an auditor's prior spatial familiarity and lived experience to judge path condition and usability. Even on streets with recent 2025 imagery, parked vehicles and pedestrian foot traffic frequently blocked our view of curb ramps, surface conditions, and path edges. Wherever continuous pathways lacked Street View coverage, remote evaluation broke down entirely.

These experiences clarified why cities struggle to maintain high-quality sidewalk datasets. Comprehensive pedestrian auditing is labor-intensive, inherently subjective, and difficult to standardize, even though that difficulty should not excuse neglecting pedestrian safety and accessibility.

### Comparing field & virtual audits

Agreement is a simple metric: the number of segments two raters agree on divided by the total number of segments.

Looking at all 28 PEDS fields as yes/no questions, agreement rates tend to be high (above 80%). But for the questions with ordered responses (Q6, Q9, Q10, Q11 and Q13), agreement rates drop about 20–30%. The 28-item mean is propped up by boxes almost nobody ticks (for example, there are no dirt trails in Chinatown or Rockridge).

**Overall rater agreement**

| Comparison | Rockridge: all 28 items | Rockridge: 5 ordered items | Chinatown: all 28 items | Chinatown: 5 ordered items |
|---|---:|---:|---:|---:|
| Street View, rater vs rater | 83.7% | 59.6% | 88.9% | 71.4% |
| Field, rater vs rater | 82.2% | 54.2% | 87.9% | 63.1% |
| Field vs Street View (all pairs) | 83.3% | 58.5% | 87.1% | 66.1% |
| Field vs Street View, different raters | 81.4% | 51.9% | 86.3% | 63.8% |
| **Field vs Street View, same rater** | **88.8%** | **78.1%** | **90.1%** | **74.5%** |

Field and Street View audits overall have comparable agreement rates (the first two rows). But when the same rater did a segment both in the field and virtually, rates jump up (the final row), suggesting the rater may matter more than the method.

**Ordered questions**

| Item | Different raters (Rockridge / Chinatown) | Same rater (Rockridge / Chinatown) | Conclusion |
|---|---:|---:|---|
| Q9 Distance from curb | 62% / 69% | 92% / 89% | One person reads it consistently across methods; raters differ in how they read it. Can be helped with more training or a definition fix. |
| Q13 Connections | 23% / 41% | 60% / 72% | We realized too late that many of us counted the number of connections for a path segment differently. |
| Q10 Width | 51% / 52% | 67% / 48% | Surprisingly low, but we were not consistent with using tape measures in the field. Width is hard to judge from Street View. |
| Q6 Condition | 58% / 70% | 73% / 72% | Weak under every comparison. Even one person doesn't rate conditions consistently, mostly splitting Fair vs Good. |
| Q11 Curb cuts | 66% / 87% | 98% / 92% | One Rockridge field rater marked "More than 4" on 24 of 26 blocks, differing from all others. |

### Agreement by segment

These interactive maps show rater agreement on each segment, across and within audit methods, for a few PEDS fields. Choose a measure (sidewalk condition, path obstructions or curb cuts) and a rating source (field, Street View, or the two compared). Dashed blocks are where raters disagree. The maps report overall agreement rates, not the same-rater and different-rater split.

<div class="mapbox" data-maps>
  <div class="mapbar">
    <b>Sidewalk ratings by block face</b>
    <div class="tabs" role="tablist" aria-label="Neighborhood">
      <button role="tab" aria-selected="true" data-src="images/Chinatown_sidewalk_condition_map.html">Chinatown</button>
      <button role="tab" aria-selected="false" data-src="images/Rockridge_sidewalk_condition_map.html">Rockridge</button>
    </div>
    <a class="full" href="images/Chinatown_sidewalk_condition_map.html" target="_blank" rel="noopener">Open full screen ↗</a>
  </div>
  <iframe src="images/Chinatown_sidewalk_condition_map.html" title="Interactive map of sidewalk ratings by block face" loading="lazy" allowfullscreen></iframe>
</div>

Agreement rate does not always indicate accuracy, as some agreements can happen by chance. Traditionally, field and virtual audits are evaluated with Cohen's kappa, which adjusts for chance. Kappa is useful when fields have a mix of answers, but our audit fields were generally dominated by a single answer (we all agreed when the sidewalks were concrete). Kappa is also usually calculated between two fixed raters. Since we have a team of raters, the disagreements speak more to rater-specific differences than to the validity of the audit method. Kappa ranges are in the [Appendix](#appendix).

### Computer vision: Tile2Net

Tile2Net successfully generated a pedestrian network with geo-referenced items and an interconnected centerline network showing their connectivity.

We built an interactive map to show the Tile2Net results for our two study areas, with comparisons to the field and virtual audits. Tile2Net uses a computer vision model to label each pixel of an aerial photo as sidewalk, crosswalk, road, or background. It then turns those pixels into polygons and draws centerlines through them to create a connected walking network. We ran it on Alameda County aerial imagery and clipped the results to each study area plus a 20 m buffer. The site is a simple web map hosted on GitHub Pages, so anyone can open it in a browser without installing anything.

The map shows the Tile2Net output as it came, without cleaning or adjusting it to look better. Sidewalks, crosswalks, and the short connections between them are drawn as lines, and the detected sidewalk, crosswalk, and road surfaces are drawn as polygons. Each study area has summary numbers for total sidewalk and crosswalk length (in meters) and total surface area (in square meters). Each layer can be turned on or off, and an info window explains how Tile2Net was built and trained and what its limitations are.

To use it, pick a study area and toggle layers to see where Tile2Net found sidewalks and where it left gaps. Turning on the road polygons shows how much of the street Tile2Net classified as road compared to sidewalk. Gaps in the network often line up with tree canopy, shadows, or faded crosswalk markings, which are the main things that keep the model from seeing the ground.

<div class="mapbox" data-maps>
  <div class="mapbar">
    <b>Tile2Net pedestrian network</b>
    <div class="tabs" role="tablist" aria-label="Neighborhood">
      <button role="tab" aria-selected="true" data-src="https://cjd23.github.io/tile2net/#chinatown/compare">Chinatown</button>
      <button role="tab" aria-selected="false" data-src="https://cjd23.github.io/tile2net/#rockridge/compare">Rockridge</button>
    </div>
    <a class="full" href="https://cjd23.github.io/tile2net/#chinatown/compare" target="_blank" rel="noopener">Open full screen ↗</a>
  </div>
  <iframe src="https://cjd23.github.io/tile2net/#chinatown/compare" title="Interactive map of the Tile2Net pedestrian network compared with audits" loading="lazy" allowfullscreen></iframe>
</div>

The main value of Tile2Net is scale. It can map an entire city's sidewalks at almost no cost, using imagery that counties already collect. That makes it a good starting point for places with no sidewalk inventory at all. But it only sees what is visible from above. It misses sidewalks under trees and covered walkways, and it can't measure curb ramps, surface condition, or pinch points. Its width estimate is an average, not a minimum clear width. Tile2Net works best as a first-pass map of where sidewalks exist, not as a replacement for checking accessibility on the ground.

### Computer vision: CitySurfaces and Mapillary

CitySurfaces produces side-by-side images with predicted material classes. With Mapillary weights, the model can label additional classes, like trees, poles, and people.

<figure class="compare">
  <div class="compare-frame">
    <img src="images/citysurfaces_pred.jpg" width="800" height="600" loading="lazy" alt="CitySurfaces segmentation of the same view: most of the sidewalk is labeled in a single material color.">
    <img class="compare-top" src="images/citysurfaces_photo.jpg" width="800" height="600" loading="lazy" alt="A Chinatown sidewalk photo taken along the sidewalk.">
    <span class="compare-tag l">Photo</span><span class="compare-tag r">Predicted classes</span>
    <span class="compare-divider"></span>
    <button type="button" class="compare-knob" role="slider" aria-label="Compare photo and CitySurfaces prediction" aria-valuemin="0" aria-valuemax="100" aria-valuenow="50" aria-valuetext="50% photo"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 6l-6 6 6 6M15 6l6 6-6 6"/></svg></button>
  </div>
  <figcaption>CitySurfaces: a Chinatown photo and its predicted material classes. Drag the slider to compare.</figcaption>
</figure>

<figure class="compare">
  <div class="compare-frame">
    <img src="images/mapillary_pred.jpg" width="762" height="612" loading="lazy" alt="Mapillary segmentation of the same corner, with sidewalk, road, curb, poles, trees, cars and a person each in a different color.">
    <img class="compare-top" src="images/mapillary_photo.jpg" width="762" height="612" loading="lazy" alt="A Rockridge street-corner photo.">
    <span class="compare-tag l">Photo</span><span class="compare-tag r">Predicted classes</span>
    <span class="compare-divider"></span>
    <button type="button" class="compare-knob" role="slider" aria-label="Compare photo and Mapillary prediction" aria-valuemin="0" aria-valuemax="100" aria-valuenow="50" aria-valuetext="50% photo"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 6l-6 6 6 6M15 6l6 6-6 6"/></svg></button>
  </div>
  <figcaption>Mapillary weights: a Rockridge corner labeled with sidewalk, curb, road, poles, vegetation, cars and people. Drag the slider to compare.</figcaption>
</figure>

To show detailed results from CitySurfaces, we created an interactive map that shows the presence of each predicted class, by location. This was built only for the Rockridge area, because the photos taken in Chinatown could not be analyzed for this purpose. We first ran our 763 Rockridge photos through the open-source CitySurfaces code with Mapillary-trained weights in Google Colab. The model labeled every pixel in each photo as one of 65 classes, like road, sidewalk, curb, vegetation and car. We then used a Python script to calculate the percent of pixels in each class for every photo. We grouped related classes into 15 features, such as sidewalk, trees and plants, curb cuts and vehicles. The script matched each photo to the GPS location saved with it and wrote everything into a single web page using Leaflet, an open-source mapping library.

The map shows how much of each photo the model labeled as the selected feature, with darker colors meaning a higher percent. There are three views. *Squares* averages all photos within a grid of 8 to 60 meter squares. *Heatmap* shows the same averages as a smoother surface. *Photo dots* show each photo on its own. Clicking a square or dot opens the photo next to the model's labels, linked to the full image in Google Drive. A table in the sidebar lists the street segments with the highest average for the selected feature. An About page explains the method, training data and limitations, and cites the papers.

<div class="mapbox">
  <div class="mapbar">
    <b>Rockridge: predicted sidewalk classes</b>
    <a class="full" href="https://cjd23.github.io/citysurfaces/" target="_blank" rel="noopener">Open full screen ↗</a>
  </div>
  <iframe src="https://cjd23.github.io/citysurfaces/" title="Interactive map of CitySurfaces predicted class presence in Rockridge" loading="lazy" allowfullscreen></iframe>
</div>

The map is useful for seeing patterns across the neighborhood, like which blocks have the most tree cover or where parked cars block the view of the sidewalk. However, the results are percentages of pixels, not counts. A curb cut close to the camera takes up more of the photo than one farther away. Because of this, the map can't be compared directly with our PEDS audit without more work.

## Limitations

### Audits

With a small team and busy schedules, we could not all participate in each field audit. In Chinatown, for 10 segments, one rater audited the same segment across two visits. Field and virtual audits were often completed by the same rater (100% of segments in Rockridge have one pair that compares the same rater, and 77% in Chinatown). These observations are not independent.

### Computer vision

We are not able to calculate the mIoU of CitySurfaces on our image dataset, which differs from the type of image the models were trained on. From a high-level spot check, we noticed that some object classes, such as curb cuts, rely greatly on the angle and photo quality.

## Conclusions

> **No single auditing method produces a ground truth.** In our study, field and virtual Street View audits achieved comparable overall agreement rates, and even two auditors standing on the same block disagreed on subjective or fast-changing items like path condition, width, and temporary obstructions.

While we hoped to demonstrate the need for large-scale human data collection, regardless of cost and labor, we no longer believe this to be a good use of resources. We found that for the majority of fields, virtual audits can perform just as well as field audits. And everywhere virtual audits perform well, computer vision can scale labeling, with potential expansion to additional fields:

| PEDS field | Can virtual audits perform well? | Can computer vision scale labeling? |
|---|---|---|
| Type of pedestrian facility | Yes | Yes |
| Path material | Yes | Yes |
| Path condition | No | No |
| Path obstructions | No | No |
| Buffer between road and path | Yes | Yes |
| Path distance from curb | No | Maybe |
| Sidewalk width | No | Maybe |
| Curb cuts | Yes | Yes |
| Sidewalk completeness / continuity | Yes | Yes |
| Connections to other sidewalks / crosswalks | Yes | Yes |

But for crucial aspects of walkability like path condition and obstructions, no method provides a perfect, or even good, solution. Even in the field, raters can reasonably disagree. Cities may need to rely on citizen engagement (like through 311 reports or Project Sidewalk mapping). More work is needed to review existing research on efficacy and coverage of these methods.

For width and distance measures, more work is needed to understand whether street-level images can be taken in a consistent enough manner to get accurate results (surely ours were not).

## Recommendations

At a high level, our method selection recommendations are as follows:

1. To begin, cities should run Tile2Net to create a sidewalk network map, if one does not exist. Tile2Net produces confidence scores. For segments and crosswalks with low confidence, municipalities can then turn to Google Street View. If those images are outdated, then workers should head out into the field.
2. Researchers should explore how cities can obtain the image datasets needed to run CitySurfaces and Mapillary. Below, we suggest attaching cameras to street cleaning vehicles, but we are not experts in this technology. Without these images and model outputs, cities will need to rely on virtual audits to capture the majority of fields.
3. Crucial temporal features like sidewalk cracks and obstructions cannot be captured by audits or computer vision. Cities need to rely on engaged citizens to report these issues, and give them tools to share issues and track progress.

| Audit type | Best used for | Limitations | Recommended role |
|---|---|---|---|
| **In-person field audits** (with custom mobile Claude tool) | Fine-grained ADA compliance: curb cut presence/slope, vertical pavement breaks, lighting adequacy, and dynamic obstructions | High labor cost and time commitment; subject to auditor fatigue and subjective judgement | Targeted verification method in high-priority routes, blocked-off blocks, and low-confidence computer vision areas |
| **Virtual audits** (Google Street View) | Rapid, remote screening of inventory features (sidewalk presence, crosswalks, major commercial obstructions) where imagery is recent and unobstructed | Low inter-rater reliability on subjective quality criteria; can be blocked by parked cars, foot traffic, vehicle traffic; only a snapshot in time (temporal mismatch) | Use as a filtering and pre-screening tool in low-density corridors with recent, clear Street View coverage |
| **Street-level computer vision** (CitySurfaces) | Pixel-level pavement material classification (concrete, brick, asphalt) when fed standardized photos | No readily available image dataset | Use as automated material and surface screening using standardized municipal images |
| **Aerial computer vision** (Tile2Net) | Network-level presence of sidewalks, crosswalks, footpaths, and general connectivity across entire neighborhoods | Subject to obstructions such as dense tree canopies; cannot detect curb cuts or sidewalk surface quality | Citywide baseline mapping to generate an initial pedestrian network |

### Implementation considerations

To gather up-to-date, standardized street-level imagery without hiring dedicated survey teams, cities can equip existing municipal fleets, such as parking enforcement, street maintenance, and city-owned vehicles, with cameras or lightweight mobile tools to capture photos passively during routine routes (ideally timed with street-sweeping days when curb views are clearest).

When computer vision is used, outputs should always include model confidence scores. Segments where Tile2Net or CitySurfaces report low confidence should be automatically flagged for targeted human review, first via Street View, and then via in-person field audit if imagery is obstructed or ambiguous.

Computer vision is not a feasible starting point for every municipality. Small, under-resourced, or rural cities may lack the budget, computing infrastructure, imagery pipelines, or specialized GIS and machine-learning staff needed to deploy, validate, and maintain open-source models. For cities facing financial or technical barriers, starting with structured virtual Street View pre-screening paired with targeted, photo-documented field audits offers a realistic, lower-cost path to building actionable sidewalk data without requiring in-house computer vision expertise.

## Contributions

**Stanley:** Participated in early project discussions; conducted 191 segment audits (117 field, including 91 in Chinatown, and 74 Street View); rebuilt the computer vision figures as before/after swipe sliders; reviewed and debugged the rater agreement notebook, verified all reported figures, and extended the analysis with a stricter five-item agreement measure and a same-rater vs different-rater split of the field and Street View comparison.

**Charlie:** Led and completed all work relating to computer vision in this project. Learned how to use and successfully applied all new computer vision methods. Worked with and led the team in collecting optimal photos for computer vision. Created both data visualization web tools to analyze computer vision results. Participated in project planning; completed field audit sessions in Chinatown and Rockridge. Completed virtual audits. Contributed to writing the final project submission.

**Clodagh:** Mapped out and assigned audit routes; collected field and virtual audit data; designed web apps and audit agreement maps (built with Claude); analyzed audit data in the rater agreement notebook; authored interim drafts and the final presentation. Acted as team leader and led in organization. Kept the team on track and on top of work throughout the semester.

**Rico:** Contributed early question conceptualization and definition of accessibility; gathered field data in both Chinatown field audits; conducted virtual audits for Chinatown and all of Rockridge; contributed to the project proposal and midterm project memo.

**Michael:** Contributed across project scoping, study area definitions, data collection, and final report synthesis. In the early stages, they supported ideation and framing for the project's research questions, core motivations, and the Chinatown study area. For data collection, they conducted both in-person field audits and virtual Google Street View audits to evaluate corridor accessibility and compare methodological trade-offs. Finally, they supported authoring the policy recommendations section and table.

## Appendix

<details markdown="1">
<summary>Rater agreement &amp; Cohen's kappa by PEDS item</summary>

| PEDS field | Agreement | Chance | Kappa range | Reading |
|---|---:|---:|---:|---|
| Q5 Gravel | 100% | 100% | n/a | Never present. No kappa possible. |
| Q8 None | 82–98% | 50–84% | 0.64–0.90 | The strongest item: substantial to almost perfect. |
| Q8 Trees | 83–94% | 51–81% | 0.46–0.71 | A real success: moderate to substantial in all six comparisons. |
| Q7 Other | 85–96% | 78–89% | 0.17–0.65 | Slight to substantial; best in Rockridge Street View. |
| Q8 Grass | 63–96% | 46–94% | 0.16–0.38 | Slight to fair throughout. |
| Q13 Connections | 16–76% | 16–50% | 0.00–0.52 | The weakest item. Chinatown field (16%) equals chance; only Chinatown Street View (0.52) is moderate. |
| Q5 Dirt/sand | 98–100% | 98–100% | 0.00–0.50 | Very rare. The 0.50 rests on a handful of ticks, so it's noise. |
| Q8 Hedges | 75–100% | 75–100% | 0.00–0.48 | Present only in Rockridge. Rockridge Street View reaches 0.48; otherwise none. |
| Q5 Brick/stone | 88–96% | 85–96% | 0.00–0.38 | Rare (~6%). Raters seldom flag the same blocks, so the few brick blocks aren't found reliably. |
| Q7 Greenery | 57–92% | 65–91% | −0.25–0.13 | At or below chance everywhere. Raters don't share a definition. |
| Q7 None | 41–72% | 47–55% | −0.12–0.42 | Weak. Follows from disagreement on the individual obstruction boxes. |
| Q7 Poles/signs | 60–84% | 61–84% | −0.10–0.58 | Inconsistent. Only Chinatown field (0.58) is clearly above chance. |
| Q9 Distance from curb | 55–81% | 45–77% | −0.09–0.62 | Mixed. Rockridge field is substantial (0.62); Chinatown is below chance. |
| Q11 Curb cuts | 50–98% | 52–98% | −0.06–0.23 | Near zero. Rockridge field's 50% comes from one rater marking "More than 4" on 24 of 26 blocks; elsewhere agreement equals chance. |
| Q7 Garbage cans | 68–90% | 54–91% | −0.05–0.45 | Moderate in Rockridge rater vs rater (0.44–0.45), where cans are common. Near chance in Chinatown, where they're rare. |
| Q6 Condition | 48–78% | 50–76% | −0.05–0.28 | Weak everywhere. Agreement is barely above chance; most splits are Fair vs Good. |
| Q5 Asphalt | 90–100% | 91–100% | −0.03–0.12 | Rare (5% of answers or fewer). Agreement equals chance. |
| Q5 Concrete | 92–100% | 93–100% | −0.03–0.10 | Nearly every block. Agreement equals chance. |
| Q7 Parked cars | 92–98% | 89–98% | −0.02–0.59 | Rare. Chinatown rater vs rater is moderate (0.50–0.59); Field vs Street View is near chance. |
| Q8 Landscape | 65–98% | 50–96% | −0.02–0.37 | Fair in Rockridge (0.26–0.37), where it's common. Too rare in Chinatown to judge. |
| Q12 Complete | 95–98% | 94–98% | −0.01–0.49 | Almost always complete. Chinatown Street View is moderate (0.49); otherwise uninformative. |
| Q10 Width | 45–70% | 43–57% | −0.01–0.29 | Weak everywhere; slight at best. |
| Q8 Fence | 98–100% | 98–100% | −0.01–0.16 | Almost never present; kappa is uninformative. |
| No sidewalk | 99–100% | 99–100% | 0 | Every block had a sidewalk. Raters agree, but kappa can't separate that from chance. |
| Q4 Footpath | 98–100% | 98–100% | 0 | Almost never present. Raters agree it's absent; kappa is uninformative. |
| Q4 Paved trail | 99–100% | 99–100% | 0 | Almost never present; kappa is uninformative. |
| Q4 Sidewalk | 98–100% | 98–100% | 0 | Almost always present; kappa is uninformative. |
| Q4 Pedestrian street | 99–100% | 99–100% | 0 | Almost never present; kappa is uninformative. |

</details>

## Citations

1. Saha, M., Saugstad, M., Maddali, H. T., Zeng, A., Holland, R., Bower, S., Dash, A., Chen, S., Li, A., Hara, K., & Froehlich, J. (2019). Project Sidewalk: A web-based crowdsourcing tool for collecting sidewalk accessibility data at scale. *CHI '19: Proceedings of the 2019 CHI Conference on Human Factors in Computing Systems*, Paper No. 62, 1–14. <https://doi.org/10.1145/3290605.3300292>
2. Deitz, S., Lobben, A., & Alferez, A. (2021). Squeaky wheels: Missing data, disability, and power in the smart city. *Big Data & Society, 8*(2). <https://doi.org/10.1177/20539517211047735>
3. Moran, M. (2026, July 4). In defense of "slow research" in urban planning. *Block by Block*. Berkeley Planning Journal. [berkeleyplanningjournal.com](https://berkeleyplanningjournal.com/blockbyblock/Blog%20Post%20Title%20One-3zaa9-zlxng-fas5f-2rpa6-eamlt)
4. Clifton, K. J., Livi Smith, A. D., & Rodriguez, D. (2007). The development and testing of an audit for the pedestrian environment. *Landscape and Urban Planning, 80*(1–2), 95–110. <https://doi.org/10.1016/j.landurbplan.2006.06.008>
5. Hosseini, M., Sevtsuk, A., Miranda, F., Cesar, R. M., & Silva, C. T. (2023). Mapping the walk: A scalable computer vision approach for generating sidewalk network datasets from aerial imagery. *Computers, Environment and Urban Systems, 101*, 101950. <https://doi.org/10.1016/j.compenvurbsys.2023.101950>
6. Hosseini, M., Miranda, F., Lin, J., & Silva, C. T. (2022). CitySurfaces: City-scale semantic segmentation of sidewalk materials. *Sustainable Cities and Society, 79*, 103630. <https://doi.org/10.1016/j.scs.2021.103630>
7. Tao, A., Sapra, K., & Catanzaro, B. (2020). Hierarchical multi-scale attention for semantic segmentation (arXiv:2005.10821). arXiv. <https://doi.org/10.48550/arXiv.2005.10821>
