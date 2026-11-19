<!-- Written by tools/make_front_page.py from docs/front_page.json. Do not edit: run the tool. -->
<figure class="at-choice" aria-labelledby="at-choice-title">
<figcaption id="at-choice-title">One trip, counted two ways</figcaption>
<p class="at-choice-what">Trip 40243377 of household 45921 goes from zone 106 to zone 101 in the morning. The trip mode choice step gives it these probabilities.</p>
<div class="at-toggle" role="radiogroup" aria-label="How the trip is counted">
<label><input type="radio" name="at-mode" value="simulate" checked> Simulate</label>
<label><input type="radio" name="at-mode" value="expect"> Expect</label>
</div>
<div class="at-plot">
<div class="at-bar" role="group" aria-label="Probabilities of the trip's mode: DRIVEALONEFREE 19.7%, SHARED2FREE 20.4%, SHARED3FREE 57.9%, WALK 2.1%">
<span class="at-seg at-s1" style="flex-grow:0.197190" tabindex="0" data-tip="DRIVEALONEFREE 19.7%" aria-label="DRIVEALONEFREE 19.7%"><b>19.7%</b></span>
<span class="at-seg at-s2" style="flex-grow:0.203603" tabindex="0" data-tip="SHARED2FREE 20.4%" aria-label="SHARED2FREE 20.4%"><b>20.4%</b></span>
<span class="at-seg at-s3 at-chosen" style="flex-grow:0.578634" tabindex="0" data-tip="SHARED3FREE 57.9%" aria-label="SHARED3FREE 57.9%"><b>57.9%</b></span>
<span class="at-seg at-s4" style="flex-grow:0.020573" tabindex="0" data-tip="WALK 2.1%" aria-label="WALK 2.1%"></span>
</div>
<div class="at-draw" style="left:77.421%"><span>draw 0.774</span></div>
</div>
<ul class="at-legend">
<li><i class="at-s1"></i>DRIVEALONEFREE</li>
<li><i class="at-s2"></i>SHARED2FREE</li>
<li><i class="at-s3"></i>SHARED3FREE</li>
<li><i class="at-s4"></i>WALK <span>2.1%</span></li>
</ul>
<p class="at-says at-says-simulate"><code>--expect off</code> The random number 0.774 falls on SHARED3FREE. The trip is counted there.</p>
<p class="at-says at-says-expect"><code>--expect stage1</code> Nothing is drawn. The trip is counted in every mode, by its probability.</p>
<details class="at-numbers"><summary>The numbers</summary>
<table><thead><tr><th>Mode</th><th>Probability</th><th>Running sum</th></tr></thead><tbody>
<tr><td>DRIVEALONEFREE</td><td>0.197190</td><td>0.197190</td></tr>
<tr><td>SHARED2FREE</td><td>0.203603</td><td>0.400793</td></tr>
<tr><td>SHARED3FREE (the draw falls here)</td><td>0.578634</td><td>0.979427</td></tr>
<tr><td>WALK</td><td>0.020573</td><td>1.000000</td></tr>
</tbody></table>
<p>The draw is 0.774210. The other 11 modes of the model are not available to this trip and have probability zero.</p>
</details>
</figure>
