import rows from './contrasts.json';
// Source: supplied saved-prediction reanalysis; no refitting in the website.
export function initContrasts(){
  const host=document.querySelector('#forecast .scene-inner');
  const panel=document.createElement('div');
  panel.className='learning-block';
  panel.innerHTML=`<span class="eyebrow">SAME CASES / FAIRER COMPARISONS</span><h3>Which model helps—and when?</h3><p>Compare forecasts on the same cases. A negative difference means the first model has less error. An interval crossing zero leaves the direction uncertain. Storm performance and performance across all hours tell different stories.</p><div class="metric-tabs" role="group" aria-label="Paired comparison subset"><button data-contrast-subset="storm" aria-pressed="true">Storm hours</button><button data-contrast-subset="all" aria-pressed="false">All hours</button></div><div class="metric-tabs" role="group" aria-label="Paired comparison lead time"><button data-contrast-h="3" aria-pressed="false">3 hours</button><button data-contrast-h="6" aria-pressed="true">6 hours</button><button data-contrast-h="12" aria-pressed="false">12 hours</button></div><div data-contrast-summary aria-live="polite"></div><details><summary>All paired comparisons for this selection</summary><div class="tw" style="overflow-x:auto"><table><thead><tr><th scope="col">First model − reference</th><th scope="col">Error difference, nT</th><th scope="col">95% interval</th></tr></thead><tbody data-contrast-rows></tbody></table></div></details><p class="micro">Exploratory reanalysis of saved test predictions. Intervals resample whole calendar months. No multiple-comparison adjustment is claimed; intervals do not measure variation across training seeds.</p><button class="text-link" data-chapter="testupdate">Read onset, peak and uncertainty findings +</button><p><a href="./data/test_contrasts_out.txt" download>Download the comparison output</a></p>`;
  host.querySelector('.evidence-verdict').after(panel);
  let subset='storm',h=6;
  const names={'stack - tcn:tcn':'Ensemble − TCN','stack - lstm:lstm':'Ensemble − LSTM','ude:coupled - tcn:tcn':'Physics − TCN','ude_hybrid:coupled - tcn:tcn':'Hybrid − TCN','ude:coupled - lstm:lstm':'Physics − LSTM','ude_hybrid:coupled - ude:coupled':'Hybrid − physics','stack - persistence':'Ensemble − persistence'};
  const value=v=>(v>0?'+':'')+v.toFixed(2);
  function draw(){
    const selected=rows.filter(r=>r.subset===subset&&r.h===h);
    panel.querySelector('[data-contrast-rows]').innerHTML=selected.map(r=>`<tr><th scope="row">${names[r.contrast]}</th><td>${value(r.diff)}</td><td>[${value(r.lo)}, ${value(r.hi)}]</td></tr>`).join('');
    panel.querySelector('[data-contrast-summary]').innerHTML=selected.filter(r=>r.contrast.startsWith('stack')).map(r=>`<p><b>${names[r.contrast]}:</b> ${value(r.diff)} nT [${value(r.lo)}, ${value(r.hi)}]. ${r.hi<0?'Lower error for the ensemble; interval stays below zero.':r.lo>0?'Lower error for the reference model; interval stays above zero.':'No clear direction; interval includes zero.'}</p>`).join('');
    panel.querySelectorAll('[data-contrast-subset]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.contrastSubset===subset)));
    panel.querySelectorAll('[data-contrast-h]').forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.contrastH===h)));
  }
  panel.querySelectorAll('[data-contrast-subset]').forEach(b=>b.onclick=()=>{subset=b.dataset.contrastSubset;draw()});
  panel.querySelectorAll('[data-contrast-h]').forEach(b=>b.onclick=()=>{h=+b.dataset.contrastH;draw()});
  draw();
  const replay=document.createElement('div');replay.className='learning-block';
  replay.innerHTML=`<span class="eyebrow">MAY 2024 / THE DEEPEST HELD-OUT STORM</span><h3>The hardest part is the sudden plunge.</h3><p>The black line is observed Dst. The coloured curves show forecasts made 3, 6 and 12 hours before each plotted observation. Recovery is broadly tracked, but rapid intensification is delayed in the forecasts, especially further ahead.</p><figure><img src="./figures/storm_replay_test.webp" loading="lazy" alt="May 2024 observed Dst reaches −406 nT. Three-, six- and twelve-hour forecasts lag the sudden fall and broadly follow recovery." style="width:100%;height:auto"><figcaption>Each curve joins successive forecasts aligned to their target times. It is not one forecast issued before the storm. This is a different comparison from the existing interactive six-hour TCN-versus-physics replay.</figcaption></figure><details><summary>What the peak and onset results mean</summary><p><b>Longer-lead peak estimates:</b> for storm events selected at −50 nT and forecast origins 7–12 hours before the peak, depth error falls from 60.1 to 43.6 nT and timing error from 9.2 to 3.2 hours versus persistence. These descriptive results cover 1,227 origins across 113 events; repeated origins are not independent events. Short-lead timing does not consistently improve, and a flat persistence curve requires a rule for tied minima.</p><p><b>Onset ranking:</b> stack AUC is 0.966, 0.929 and 0.854 at 3, 6 and 12 hours. Higher means better separation of onset and non-onset cases; these are not percentages of correct predictions. Model estimates are similar and do not establish a paired winner. Maximum test TSS uses a threshold selected on that test and is diagnostic only.</p><p><b>Scope:</b> −406 nT in the test is less deep than −422 nT in development. This event does not demonstrate extrapolation beyond the deepest development storm.</p></details>`;
  const events = document.createElement('section');
  events.className = 'learning-block';
  events.innerHTML = `
    <h3>How many severe storms did the ensemble catch?</h3>
    <p>Across the 2021–2025 test years, 26 severe events qualified for the six-hour warning analysis. A severe event reached −100 nT. Changing when the forecast raised an alarm changed how often it caught one.</p>
    <div class="tw" style="overflow-x:auto"><table>
      <caption>Six-hour warnings for the same 26 events</caption>
      <thead><tr><th scope="col">Alarm threshold</th><th scope="col">Events detected</th><th scope="col">Alarm episodes</th><th scope="col">False alarms among alerts</th></tr></thead>
      <tbody>
        <tr><th scope="row">−100 nT</th><td>8%</td><td>26</td><td>27%</td></tr>
        <tr><th scope="row">−80 nT</th><td>19%</td><td>57</td><td>53%</td></tr>
        <tr><th scope="row">−60 nT</th><td>46%</td><td>131</td><td>79%</td></tr>
      </tbody>
    </table></div>
    <p>At −100 nT, the ensemble caught about two storms. At −60 nT, it caught about twelve, while nearly four out of five alerts were false. This retrospective comparison leaves the choice of an operational alarm threshold open.</p>
    <details><summary>How this relates to the hourly score</summary><p>The hourly score includes storms already underway. Here the unit is an event or an alarm episode. The original P2 endpoint, event-level TSS, remains unresolved because these counts give the share of alerts that were false. TSS also needs the share of non-event opportunities that triggered an alert.</p></details>
    <details><summary>Did physics help on the strongest development storms?</summary><p>A separate experiment withheld 32 development storms reaching −150 nT or lower and evaluated 4,341 forecast origins. For targets at or below −100 nT, the six-hour TCN error was 74.1 nT and the physics-plus-residual model’s error was 76.3 nT. The paired difference was −2.2 nT (95% interval −4.2 to +0.3). The intervals also crossed zero at three and twelve hours, leaving the advantage uncertain. The separate question of whether energy injection saturates at high driving remains open.</p></details>`;
  panel.after(events, replay);
}
