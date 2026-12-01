## Artifacts file structure

- 🟨 **Phase membership:** applies to the item and all nested items unless a more specific label overrides it.
- 🟩 **Files:** shown in green where the viewer supports text colors.
- **Bold text:** notes.
- **Scope:** final artifacts only: what a finished campaign leaves in its tree. Transient and crash-only items (a running trial's resume checkpoints, crash logs, NCCL traces, ...) are omitted.
- **Config-conditional items:** included, with a note naming the setting they are written under (`loss.*`, `reporting.*`, `manifold-viz.*`: the `config/train/` and `config/harness/` yamls; `hpo-coords`, `n-trials-refine`, `trainval`: the study's yaml).
- **GROUP:** a secondary eval group (`native-macro`, `joint`, `joint-macro`), written only with its `reporting.eval` switch on (`native-macro`, `joint`, `joint-macro`).
- **Manifold viz trials:** in screen and refine, the seeds inside the `manifold-viz.n-seeds` window starting at `manifold-viz.n-seeds-offset`; in test, every trial.

Click a directory's disclosure arrow to collapse or expand its nested items. All directories start expanded.

<!--
Rendering and maintenance:
- This is HTML inside Markdown. Keep the complete tree outside code fences.
- Keep the HTML block below contiguous: no blank lines between its opening and closing div tags.
- Use <strong> and <code> inside the tree, not **bold** or Markdown backticks.
- Change <details open> to <details> for any directory that should start collapsed.
- Inline styling supplies green filenames and yellow phase highlights. The colored square markers remain meaningful when a renderer strips these styles (for example, GitHub).
- A renderer that disables raw HTML cannot display the interactive tree.
- Directory slashes have been made consistent. The original model.pt ==trainval is interpreted as model.pt with a trainval phase label.
-->

<div style="overflow-x:auto;">
<ul style="list-style:none;margin:0;padding-left:0;">
  <li>
    <details open>
      <summary style="cursor:pointer;line-height:1.6;"><code>CAMP/</code></summary>
      <ul style="list-style:none;margin:0;padding-left:1.15em;">
        <li>
          <details open>
            <summary style="cursor:pointer;line-height:1.6;"><code>_study/</code></summary>
            <ul style="list-style:none;margin:0;padding-left:1.15em;">
              <li>
                <details open>
                  <summary style="cursor:pointer;line-height:1.6;"><code>STUDY/</code></summary>
                  <ul style="list-style:none;margin:0;padding-left:1.15em;">
                    <li>
                      <details open>
                        <summary style="cursor:pointer;line-height:1.6;"><code>_phase/</code></summary>
                        <ul style="list-style:none;margin:0;padding-left:1.15em;">
                          <li>
                            <details open>
                              <summary style="cursor:pointer;line-height:1.6;"><code>PHASE/</code> <strong>(refine only if the study's n-trials-refine is set, trainval only if its trainval: true, test once test.py has been run)</strong></summary>
                              <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                <li>
                                  <details open>
                                    <summary style="cursor:pointer;line-height:1.6;"><code>_dataset/</code></summary>
                                    <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                      <li>
                                        <details open>
                                          <summary style="cursor:pointer;line-height:1.6;"><code>DATASET/</code></summary>
                                          <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                            <li>
                                              <details open>
                                                <summary style="cursor:pointer;line-height:1.6;"><code>_arm/</code></summary>
                                                <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                  <li>
                                                    <details open>
                                                      <summary style="cursor:pointer;line-height:1.6;"><code>ARM/</code></summary>
                                                      <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                        <li>
                                                          <details open>
                                                            <summary style="cursor:pointer;line-height:1.6;"><code>_coord/</code></summary>
                                                            <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                              <li>
                                                                <details open>
                                                                  <summary style="cursor:pointer;line-height:1.6;"><code>COORD/</code></summary>
                                                                  <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                    <li>
                                                                      <details open>
                                                                        <summary style="cursor:pointer;line-height:1.6;"><code>_trial/</code></summary>
                                                                        <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                          <li>
                                                                            <details open>
                                                                              <summary style="cursor:pointer;line-height:1.6;"><code>TRIAL_IDX/</code></summary>
                                                                              <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                <li>
                                                                                  <details open>
                                                                                    <summary style="cursor:pointer;line-height:1.6;"><code>eval/</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine, test</span></span></summary>
                                                                                    <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                      <li>
                                                                                        <details open>
                                                                                          <summary style="cursor:pointer;line-height:1.6;"><code>all/</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine</span></span></summary>
                                                                                          <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                            <li>
                                                                                              <details open>
                                                                                                <summary style="cursor:pointer;line-height:1.6;"><code>EVAL_IDX/</code></summary>
                                                                                                <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                                  <li>
                                                                                                    <details open>
                                                                                                      <summary style="cursor:pointer;line-height:1.6;"><code>secondary/</code> <strong>(GROUP: each secondary eval group on under reporting.eval)</strong></summary>
                                                                                                      <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                                        <li style="line-height:1.6;">🟩 <code style="color:#218739;">scores_GROUP.json</code></li>
                                                                                                      </ul>
                                                                                                    </details>
                                                                                                  </li>
                                                                                                  <li>
                                                                                                    <details open>
                                                                                                      <summary style="cursor:pointer;line-height:1.6;"><code>viz/</code> <strong>(manifold viz trials only)</strong></summary>
                                                                                                      <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                                        <li>
                                                                                                          <details open>
                                                                                                            <summary style="cursor:pointer;line-height:1.6;"><code>cache/</code></summary>
                                                                                                            <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                                              <li style="line-height:1.6;">🟩 <code style="color:#218739;">embs.npz</code> <strong>(manifold-viz.store-cache: true)</strong></li>
                                                                                                              <li style="line-height:1.6;">🟩 <code style="color:#218739;">orient_ref.pkl</code> <strong>(evals with vanilla/ stills)</strong></li>
                                                                                                              <li style="line-height:1.6;">🟩 <code style="color:#218739;">projections.npz</code></li>
                                                                                                              <li style="line-height:1.6;">🟩 <code style="color:#218739;">projections_pooled.npz</code> <strong>(manifold-viz.pooled.enabled: true)</strong></li>
                                                                                                            </ul>
                                                                                                          </details>
                                                                                                        </li>
                                                                                                        <li>
                                                                                                          <details open>
                                                                                                            <summary style="cursor:pointer;line-height:1.6;"><code>pooled/</code> <strong>(manifold-viz.pooled.enabled: true; same evals as vanilla/)</strong></summary>
                                                                                                            <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                                              <li style="line-height:1.6;">🟩 <code style="color:#218739;">2panel/{pca, tsne, umap}/{id, joint_id, joint_ood, joint, ood}.png</code> <strong>(manifold-viz.plot-2panel: true)</strong></li>
                                                                                                              <li style="line-height:1.6;">🟩 <code style="color:#218739;">6panel/{id, joint_id, joint_ood, joint, ood}.png</code> <strong>(manifold-viz.plot-6panel: true)</strong></li>
                                                                                                              <li style="line-height:1.6;">🟩 <code style="color:#218739;">7panel/{pca, tsne, umap}/joint.png</code> <strong>(manifold-viz.plot-7panel: true)</strong></li>
                                                                                                            </ul>
                                                                                                          </details>
                                                                                                        </li>
                                                                                                        <li>
                                                                                                          <details open>
                                                                                                            <summary style="cursor:pointer;line-height:1.6;"><code>vanilla/</code> <strong>(manifold-viz.stills: all for every eval; marked for eval 0, the trial's best and the coord's selected only)</strong></summary>
                                                                                                            <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                                              <li style="line-height:1.6;">🟩 <code style="color:#218739;">2panel/{pca, tsne, umap}/{id, joint_id, joint_ood, joint, ood}.png</code> <strong>(manifold-viz.plot-2panel: true)</strong></li>
                                                                                                              <li style="line-height:1.6;">🟩 <code style="color:#218739;">6panel/{id, joint_id, joint_ood, joint, ood}.png</code> <strong>(manifold-viz.plot-6panel: true)</strong></li>
                                                                                                              <li style="line-height:1.6;">🟩 <code style="color:#218739;">7panel/{pca, tsne, umap}/joint.png</code> <strong>(manifold-viz.plot-7panel: true)</strong></li>
                                                                                                            </ul>
                                                                                                          </details>
                                                                                                        </li>
                                                                                                      </ul>
                                                                                                    </details>
                                                                                                  </li>
                                                                                                  <li style="line-height:1.6;">🟩 <code style="color:#218739;">scores.json</code></li>
                                                                                                </ul>
                                                                                              </details>
                                                                                            </li>
                                                                                          </ul>
                                                                                        </details>
                                                                                      </li>
                                                                                      <li>
                                                                                        <details open>
                                                                                          <summary style="cursor:pointer;line-height:1.6;"><code>best/</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine</span></span></summary>
                                                                                          <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                            <li>
                                                                                              <details open>
                                                                                                <summary style="cursor:pointer;line-height:1.6;"><code>secondary/</code> <strong>(GROUP: each secondary eval group on under reporting.eval)</strong></summary>
                                                                                                <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                                  <li style="line-height:1.6;">🟩 <code style="color:#218739;">scores_GROUP.json</code></li>
                                                                                                </ul>
                                                                                              </details>
                                                                                            </li>
                                                                                            <li>
                                                                                              <details open>
                                                                                                <summary style="cursor:pointer;line-height:1.6;"><code>viz/</code> <strong>(manifold viz trials only)</strong></summary>
                                                                                                <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                                  <li>
                                                                                                    <details open>
                                                                                                      <summary style="cursor:pointer;line-height:1.6;"><code>pooled/</code> <strong>(manifold-viz.pooled.enabled: true)</strong></summary>
                                                                                                      <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                                        <li style="line-height:1.6;">🟩 <code style="color:#218739;">2panel/{pca, tsne, umap}/{id, joint_id, joint_ood, joint, ood}.png</code> <strong>(manifold-viz.plot-2panel: true)</strong></li>
                                                                                                        <li style="line-height:1.6;">🟩 <code style="color:#218739;">6panel/{id, joint_id, joint_ood, joint, ood}.png</code> <strong>(manifold-viz.plot-6panel: true)</strong></li>
                                                                                                        <li style="line-height:1.6;">🟩 <code style="color:#218739;">7panel/{pca, tsne, umap}/joint.png</code> <strong>(manifold-viz.plot-7panel: true)</strong></li>
                                                                                                      </ul>
                                                                                                    </details>
                                                                                                  </li>
                                                                                                  <li>
                                                                                                    <details open>
                                                                                                      <summary style="cursor:pointer;line-height:1.6;"><code>vanilla/</code></summary>
                                                                                                      <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                                        <li style="line-height:1.6;">🟩 <code style="color:#218739;">2panel/{pca, tsne, umap}/{id, joint_id, joint_ood, joint, ood}.png</code> <strong>(manifold-viz.plot-2panel: true)</strong></li>
                                                                                                        <li style="line-height:1.6;">🟩 <code style="color:#218739;">6panel/{id, joint_id, joint_ood, joint, ood}.png</code> <strong>(manifold-viz.plot-6panel: true)</strong></li>
                                                                                                        <li style="line-height:1.6;">🟩 <code style="color:#218739;">7panel/{pca, tsne, umap}/joint.png</code> <strong>(manifold-viz.plot-7panel: true)</strong></li>
                                                                                                      </ul>
                                                                                                    </details>
                                                                                                  </li>
                                                                                                </ul>
                                                                                              </details>
                                                                                            </li>
                                                                                            <li style="line-height:1.6;">🟩 <code style="color:#218739;">scores.json</code></li>
                                                                                          </ul>
                                                                                        </details>
                                                                                      </li>
                                                                                      <li>
                                                                                        <details open>
                                                                                          <summary style="cursor:pointer;line-height:1.6;"><code>sel/</code></summary>
                                                                                          <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                            <li>
                                                                                              <details open>
                                                                                                <summary style="cursor:pointer;line-height:1.6;"><code>secondary/</code> <strong>(GROUP: each secondary eval group on under reporting.eval)</strong></summary>
                                                                                                <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                                  <li style="line-height:1.6;">🟩 <code style="color:#218739;">scores_GROUP.json</code></li>
                                                                                                </ul>
                                                                                              </details>
                                                                                            </li>
                                                                                            <li>
                                                                                              <details open>
                                                                                                <summary style="cursor:pointer;line-height:1.6;"><code>viz/</code> <strong>(manifold viz trials only)</strong></summary>
                                                                                                <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                                  <li>
                                                                                                    <details open>
                                                                                                      <summary style="cursor:pointer;line-height:1.6;"><code>cache/</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">test</span></span></summary>
                                                                                                      <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                                        <li style="line-height:1.6;">🟩 <code style="color:#218739;">embs.npz</code> <strong>(manifold-viz.store-cache: true)</strong></li>
                                                                                                        <li style="line-height:1.6;">🟩 <code style="color:#218739;">orient_ref.pkl</code></li>
                                                                                                        <li style="line-height:1.6;">🟩 <code style="color:#218739;">projections.npz</code></li>
                                                                                                      </ul>
                                                                                                    </details>
                                                                                                  </li>
                                                                                                  <li>
                                                                                                    <details open>
                                                                                                      <summary style="cursor:pointer;line-height:1.6;"><code>pooled/</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine</span></span> <strong>(manifold-viz.pooled.enabled: true)</strong></summary>
                                                                                                      <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                                        <li style="line-height:1.6;">🟩 <code style="color:#218739;">2panel/{pca, tsne, umap}/{id, joint_id, joint_ood, joint, ood}.png</code> <strong>(manifold-viz.plot-2panel: true)</strong></li>
                                                                                                        <li style="line-height:1.6;">🟩 <code style="color:#218739;">6panel/{id, joint_id, joint_ood, joint, ood}.png</code> <strong>(manifold-viz.plot-6panel: true)</strong></li>
                                                                                                        <li style="line-height:1.6;">🟩 <code style="color:#218739;">7panel/{pca, tsne, umap}/joint.png</code> <strong>(manifold-viz.plot-7panel: true)</strong></li>
                                                                                                      </ul>
                                                                                                    </details>
                                                                                                  </li>
                                                                                                  <li>
                                                                                                    <details open>
                                                                                                      <summary style="cursor:pointer;line-height:1.6;"><code>vanilla/</code></summary>
                                                                                                      <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                                        <li style="line-height:1.6;">🟩 <code style="color:#218739;">2panel/{pca, tsne, umap}/{id, joint_id, joint_ood, joint, ood}.png</code> <strong>(manifold-viz.plot-2panel: true)</strong></li>
                                                                                                        <li style="line-height:1.6;">🟩 <code style="color:#218739;">6panel/{id, joint_id, joint_ood, joint, ood}.png</code> <strong>(manifold-viz.plot-6panel: true)</strong></li>
                                                                                                        <li style="line-height:1.6;">🟩 <code style="color:#218739;">7panel/{pca, tsne, umap}/joint.png</code> <strong>(manifold-viz.plot-7panel: true)</strong></li>
                                                                                                      </ul>
                                                                                                    </details>
                                                                                                  </li>
                                                                                                </ul>
                                                                                              </details>
                                                                                            </li>
                                                                                            <li style="line-height:1.6;">🟩 <code style="color:#218739;">scores.json</code></li>
                                                                                          </ul>
                                                                                        </details>
                                                                                      </li>
                                                                                    </ul>
                                                                                  </details>
                                                                                </li>
                                                                                <li>
                                                                                  <details open>
                                                                                    <summary style="cursor:pointer;line-height:1.6;"><code>learning_curves/</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine, trainval</span></span> <strong>(solo blank optim.png if selected checkpoint is 0 i.e. base)</strong></summary>
                                                                                    <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                      <li>
                                                                                        <details open>
                                                                                          <summary style="cursor:pointer;line-height:1.6;"><code>secondary/</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine</span></span> <strong>(GROUP: each secondary eval group on under reporting.eval)</strong></summary>
                                                                                          <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                            <li style="line-height:1.6;">🟩 <code style="color:#218739;">scores_GROUP.png</code></li>
                                                                                          </ul>
                                                                                        </details>
                                                                                      </li>
                                                                                      <li style="line-height:1.6;">🟩 <code style="color:#218739;">bias.png</code> <strong>(BCE-family loss, loss.crit: bce / bif-bce, with a learnable logit bias)</strong></li>
                                                                                      <li style="line-height:1.6;">🟩 <code style="color:#218739;">KL.png</code> <strong>(InfoNCE loss, loss.crit: xnce, with reporting.batch-diagnostics.sim-targ-stats: true)</strong></li>
                                                                                      <li style="line-height:1.6;">🟩 <code style="color:#218739;">logscale.png</code></li>
                                                                                      <li style="line-height:1.6;">🟩 <code style="color:#218739;">optim.png</code></li>
                                                                                      <li style="line-height:1.6;">🟩 <code style="color:#218739;">scale.png</code></li>
                                                                                      <li style="line-height:1.6;">🟩 <code style="color:#218739;">scores.png</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine</span></span></li>
                                                                                      <li style="line-height:1.6;">🟩 <code style="color:#218739;">sim_grad_entropy.png</code> <strong>(InfoNCE loss, loss.crit: xnce, with reporting.batch-diagnostics.sim-targ-stats: true)</strong></li>
                                                                                      <li style="line-height:1.6;">🟩 <code style="color:#218739;">sim_targ_train.png</code> <strong>(reporting.batch-diagnostics.sim-targ-stats or sim-grad-sums: true)</strong></li>
                                                                                      <li style="line-height:1.6;">🟩 <code style="color:#218739;">sim_targ_val_{id, ood, comb}.png</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine</span></span> <strong>(none for a partition with fewer samples than the global eval batch)</strong></li>
                                                                                      <li style="line-height:1.6;">🟩 <code style="color:#218739;">unitless_loss_blend.png</code> <strong>(loss.unitless: true over a loss blend, loss.blend.type: loss with 0 &lt; loss.blend.lambda &lt; 1, with reporting.batch-diagnostics.sim-targ-stats: true)</strong></li>
                                                                                    </ul>
                                                                                  </details>
                                                                                </li>
                                                                                <li>
                                                                                  <details open>
                                                                                    <summary style="cursor:pointer;line-height:1.6;"><code>logs/</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine, trainval</span></span> <strong>(empty if reporting.logging: false)</strong></summary>
                                                                                    <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                      <li>
                                                                                        <details open>
                                                                                          <summary style="cursor:pointer;line-height:1.6;"><code>batch/</code></summary>
                                                                                          <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                            <li style="line-height:1.6;">🟩 <code style="color:#218739;">general.log</code></li>
                                                                                            <li style="line-height:1.6;">🟩 <code style="color:#218739;">grad_norm.log</code> <strong>(any of reporting.batch-diagnostics.{emb-logit-grads, grad-norm-model, delta-norm-model}: true)</strong></li>
                                                                                            <li style="line-height:1.6;">🟩 <code style="color:#218739;">kl.log</code> <strong>(reporting.batch-diagnostics.sim-targ-stats: true; loss.crit: xnce)</strong></li>
                                                                                            <li style="line-height:1.6;">🟩 <code style="color:#218739;">scale_bias.log</code></li>
                                                                                            <li style="line-height:1.6;">🟩 <code style="color:#218739;">sim_targ.log</code> <strong>(reporting.batch-diagnostics.sim-targ-stats: true)</strong></li>
                                                                                            <li style="line-height:1.6;">🟩 <code style="color:#218739;">text_toks.log</code> <strong>(reporting.batch-diagnostics.text-toks: true)</strong></li>
                                                                                          </ul>
                                                                                        </details>
                                                                                      </li>
                                                                                      <li style="line-height:1.6;">🟩 <code style="color:#218739;">epoch.log</code></li>
                                                                                      <li style="line-height:1.6;">🟩 <code style="color:#218739;">eval.log</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine</span></span></li>
                                                                                      <li style="line-height:1.6;">🟩 <code style="color:#218739;">init.log</code></li>
                                                                                      <li style="line-height:1.6;">🟩 <code style="color:#218739;">text_eval.log</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine</span></span></li>
                                                                                      <li style="line-height:1.6;">🟩 <code style="color:#218739;">text_train.log</code></li>
                                                                                    </ul>
                                                                                  </details>
                                                                                </li>
                                                                                <li>
                                                                                  <details open>
                                                                                    <summary style="cursor:pointer;line-height:1.6;"><code>viz_dyn/</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine</span></span> <strong>(manifold viz trials only)</strong></summary>
                                                                                    <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                      <li>
                                                                                        <details open>
                                                                                          <summary style="cursor:pointer;line-height:1.6;"><code>pooled/</code> <strong>(manifold-viz.pooled.enabled: true)</strong></summary>
                                                                                          <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                            <li style="line-height:1.6;">🟩 <code style="color:#218739;">2panel/{pca, tsne, umap}/{id, joint_id, joint_ood, joint, ood}.gif</code> <strong>(manifold-viz.plot-2panel: true)</strong></li>
                                                                                            <li style="line-height:1.6;">🟩 <code style="color:#218739;">6panel/{id, joint_id, joint_ood, joint, ood}.gif</code> <strong>(manifold-viz.plot-6panel: true)</strong></li>
                                                                                            <li style="line-height:1.6;">🟩 <code style="color:#218739;">7panel/{pca, tsne, umap}/joint.gif</code> <strong>(manifold-viz.plot-7panel: true)</strong></li>
                                                                                          </ul>
                                                                                        </details>
                                                                                      </li>
                                                                                      <li>
                                                                                        <details open>
                                                                                          <summary style="cursor:pointer;line-height:1.6;"><code>vanilla/</code></summary>
                                                                                          <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                            <li style="line-height:1.6;">🟩 <code style="color:#218739;">2panel/{pca, tsne, umap}/{id, joint_id, joint_ood, joint, ood}.gif</code> <strong>(manifold-viz.plot-2panel: true)</strong></li>
                                                                                            <li style="line-height:1.6;">🟩 <code style="color:#218739;">6panel/{id, joint_id, joint_ood, joint, ood}.gif</code> <strong>(manifold-viz.plot-6panel: true)</strong></li>
                                                                                            <li style="line-height:1.6;">🟩 <code style="color:#218739;">7panel/{pca, tsne, umap}/joint.gif</code> <strong>(manifold-viz.plot-7panel: true)</strong></li>
                                                                                          </ul>
                                                                                        </details>
                                                                                      </li>
                                                                                    </ul>
                                                                                  </details>
                                                                                </li>
                                                                                <li style="line-height:1.6;">🟩 <code style="color:#218739;">.lock</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine, trainval</span></span></li>
                                                                                <li style="line-height:1.6;">🟩 <code style="color:#218739;">data_trial.pkl</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine, trainval</span></span></li>
                                                                                <li style="line-height:1.6;">🟩 <code style="color:#218739;">model.pt</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">trainval</span></span></li>
                                                                                <li style="line-height:1.6;">🟩 <code style="color:#218739;">trial_metadata.json</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine, trainval</span></span></li>
                                                                              </ul>
                                                                            </details>
                                                                          </li>
                                                                        </ul>
                                                                      </details>
                                                                    </li>
                                                                    <li>
                                                                      <details open>
                                                                        <summary style="cursor:pointer;line-height:1.6;"><code>coord_summary/</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine</span></span></summary>
                                                                        <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                          <li>
                                                                            <details open>
                                                                              <summary style="cursor:pointer;line-height:1.6;"><code>secondary/</code> <strong>(GROUP: each secondary eval group on under reporting.eval)</strong></summary>
                                                                              <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                <li style="line-height:1.6;">🟩 <code style="color:#218739;">chkpt_means_GROUP.pkl</code></li>
                                                                                <li style="line-height:1.6;">🟩 <code style="color:#218739;">chkpt_means_GROUP.png</code></li>
                                                                                <li style="line-height:1.6;">🟩 <code style="color:#218739;">scores_agg_GROUP.json</code></li>
                                                                                <li style="line-height:1.6;">🟩 <code style="color:#218739;">scores_trials_GROUP.json</code></li>
                                                                              </ul>
                                                                            </details>
                                                                          </li>
                                                                          <li style="line-height:1.6;">🟩 <code style="color:#218739;">chkpt_means.pkl</code></li>
                                                                          <li style="line-height:1.6;">🟩 <code style="color:#218739;">chkpt_means.png</code></li>
                                                                          <li style="line-height:1.6;">🟩 <code style="color:#218739;">scores_agg.json</code> <strong>(selected checkpoint)</strong></li>
                                                                          <li style="line-height:1.6;">🟩 <code style="color:#218739;">scores_trials.json</code> <strong>(selected checkpoint)</strong></li>
                                                                        </ul>
                                                                      </details>
                                                                    </li>
                                                                    <li style="line-height:1.6;">🟩 <code style="color:#218739;">.lock</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine, trainval</span></span></li>
                                                                    <li style="line-height:1.6;">🟩 <code style="color:#218739;">config.json</code></li>
                                                                    <li style="line-height:1.6;">🟩 <code style="color:#218739;">coord_metadata.json</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine, trainval</span></span></li>
                                                                    <li style="line-height:1.6;">🟩 <code style="color:#218739;">overrides.json</code></li>
                                                                  </ul>
                                                                </details>
                                                              </li>
                                                            </ul>
                                                          </details>
                                                        </li>
                                                        <li>
                                                          <details open>
                                                            <summary style="cursor:pointer;line-height:1.6;"><code>arm_summary/</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine, test</span></span></summary>
                                                            <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                              <li>
                                                                <details open>
                                                                  <summary style="cursor:pointer;line-height:1.6;"><code>best_coord/</code></summary>
                                                                  <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                    <li>
                                                                      <details open>
                                                                        <summary style="cursor:pointer;line-height:1.6;"><code>TRIAL_IDX/</code></summary>
                                                                        <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                          <li>
                                                                            <details open>
                                                                              <summary style="cursor:pointer;line-height:1.6;"><code>eval/</code></summary>
                                                                              <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                <li>
                                                                                  <details open>
                                                                                    <summary style="cursor:pointer;line-height:1.6;"><code>best/</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine</span></span></summary>
                                                                                    <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                      <li>
                                                                                        <details open>
                                                                                          <summary style="cursor:pointer;line-height:1.6;"><code>secondary/</code> <strong>(GROUP: each secondary eval group on under reporting.eval)</strong></summary>
                                                                                          <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                            <li style="line-height:1.6;">🟩 <code style="color:#218739;">scores_GROUP.json</code></li>
                                                                                          </ul>
                                                                                        </details>
                                                                                      </li>
                                                                                      <li>
                                                                                        <details open>
                                                                                          <summary style="cursor:pointer;line-height:1.6;"><code>viz/</code> <strong>(manifold viz trials only)</strong></summary>
                                                                                          <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                            <li>
                                                                                              <details open>
                                                                                                <summary style="cursor:pointer;line-height:1.6;"><code>pooled/</code> <strong>(manifold-viz.pooled.enabled: true)</strong></summary>
                                                                                                <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                                  <li style="line-height:1.6;">🟩 <code style="color:#218739;">2panel/{pca, tsne, umap}/{id, joint_id, joint_ood, joint, ood}.png</code> <strong>(manifold-viz.plot-2panel: true)</strong></li>
                                                                                                  <li style="line-height:1.6;">🟩 <code style="color:#218739;">6panel/{id, joint_id, joint_ood, joint, ood}.png</code> <strong>(manifold-viz.plot-6panel: true)</strong></li>
                                                                                                  <li style="line-height:1.6;">🟩 <code style="color:#218739;">7panel/{pca, tsne, umap}/joint.png</code> <strong>(manifold-viz.plot-7panel: true)</strong></li>
                                                                                                </ul>
                                                                                              </details>
                                                                                            </li>
                                                                                            <li>
                                                                                              <details open>
                                                                                                <summary style="cursor:pointer;line-height:1.6;"><code>vanilla/</code></summary>
                                                                                                <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                                  <li style="line-height:1.6;">🟩 <code style="color:#218739;">2panel/{pca, tsne, umap}/{id, joint_id, joint_ood, joint, ood}.png</code> <strong>(manifold-viz.plot-2panel: true)</strong></li>
                                                                                                  <li style="line-height:1.6;">🟩 <code style="color:#218739;">6panel/{id, joint_id, joint_ood, joint, ood}.png</code> <strong>(manifold-viz.plot-6panel: true)</strong></li>
                                                                                                  <li style="line-height:1.6;">🟩 <code style="color:#218739;">7panel/{pca, tsne, umap}/joint.png</code> <strong>(manifold-viz.plot-7panel: true)</strong></li>
                                                                                                </ul>
                                                                                              </details>
                                                                                            </li>
                                                                                          </ul>
                                                                                        </details>
                                                                                      </li>
                                                                                      <li style="line-height:1.6;">🟩 <code style="color:#218739;">scores.json</code></li>
                                                                                    </ul>
                                                                                  </details>
                                                                                </li>
                                                                                <li>
                                                                                  <details open>
                                                                                    <summary style="cursor:pointer;line-height:1.6;"><code>sel/</code></summary>
                                                                                    <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                      <li>
                                                                                        <details open>
                                                                                          <summary style="cursor:pointer;line-height:1.6;"><code>secondary/</code> <strong>(GROUP: each secondary eval group on under reporting.eval)</strong></summary>
                                                                                          <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                            <li style="line-height:1.6;">🟩 <code style="color:#218739;">scores_GROUP.json</code></li>
                                                                                          </ul>
                                                                                        </details>
                                                                                      </li>
                                                                                      <li>
                                                                                        <details open>
                                                                                          <summary style="cursor:pointer;line-height:1.6;"><code>viz/</code> <strong>(manifold viz trials only)</strong></summary>
                                                                                          <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                            <li>
                                                                                              <details open>
                                                                                                <summary style="cursor:pointer;line-height:1.6;"><code>pooled/</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine</span></span> <strong>(manifold-viz.pooled.enabled: true)</strong></summary>
                                                                                                <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                                  <li style="line-height:1.6;">🟩 <code style="color:#218739;">2panel/{pca, tsne, umap}/{id, joint_id, joint_ood, joint, ood}.png</code> <strong>(manifold-viz.plot-2panel: true)</strong></li>
                                                                                                  <li style="line-height:1.6;">🟩 <code style="color:#218739;">6panel/{id, joint_id, joint_ood, joint, ood}.png</code> <strong>(manifold-viz.plot-6panel: true)</strong></li>
                                                                                                  <li style="line-height:1.6;">🟩 <code style="color:#218739;">7panel/{pca, tsne, umap}/joint.png</code> <strong>(manifold-viz.plot-7panel: true)</strong></li>
                                                                                                </ul>
                                                                                              </details>
                                                                                            </li>
                                                                                            <li>
                                                                                              <details open>
                                                                                                <summary style="cursor:pointer;line-height:1.6;"><code>vanilla/</code></summary>
                                                                                                <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                                  <li style="line-height:1.6;">🟩 <code style="color:#218739;">2panel/{pca, tsne, umap}/{id, joint_id, joint_ood, joint, ood}.png</code> <strong>(manifold-viz.plot-2panel: true)</strong></li>
                                                                                                  <li style="line-height:1.6;">🟩 <code style="color:#218739;">6panel/{id, joint_id, joint_ood, joint, ood}.png</code> <strong>(manifold-viz.plot-6panel: true)</strong></li>
                                                                                                  <li style="line-height:1.6;">🟩 <code style="color:#218739;">7panel/{pca, tsne, umap}/joint.png</code> <strong>(manifold-viz.plot-7panel: true)</strong></li>
                                                                                                </ul>
                                                                                              </details>
                                                                                            </li>
                                                                                          </ul>
                                                                                        </details>
                                                                                      </li>
                                                                                      <li style="line-height:1.6;">🟩 <code style="color:#218739;">scores.json</code></li>
                                                                                    </ul>
                                                                                  </details>
                                                                                </li>
                                                                              </ul>
                                                                            </details>
                                                                          </li>
                                                                          <li>
                                                                            <details open>
                                                                              <summary style="cursor:pointer;line-height:1.6;"><code>learning_curves/</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine</span></span></summary>
                                                                              <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                <li>
                                                                                  <details open>
                                                                                    <summary style="cursor:pointer;line-height:1.6;"><code>secondary/</code> <strong>(GROUP: each secondary eval group on under reporting.eval)</strong></summary>
                                                                                    <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                      <li style="line-height:1.6;">🟩 <code style="color:#218739;">scores_GROUP.png</code></li>
                                                                                    </ul>
                                                                                  </details>
                                                                                </li>
                                                                                <li style="line-height:1.6;">🟩 <code style="color:#218739;">bias.png</code> <strong>(BCE-family loss, loss.crit: bce / bif-bce, with a learnable logit bias)</strong></li>
                                                                                <li style="line-height:1.6;">🟩 <code style="color:#218739;">KL.png</code> <strong>(InfoNCE loss, loss.crit: xnce, with reporting.batch-diagnostics.sim-targ-stats: true)</strong></li>
                                                                                <li style="line-height:1.6;">🟩 <code style="color:#218739;">logscale.png</code></li>
                                                                                <li style="line-height:1.6;">🟩 <code style="color:#218739;">optim.png</code></li>
                                                                                <li style="line-height:1.6;">🟩 <code style="color:#218739;">scale.png</code></li>
                                                                                <li style="line-height:1.6;">🟩 <code style="color:#218739;">scores.png</code></li>
                                                                                <li style="line-height:1.6;">🟩 <code style="color:#218739;">sim_grad_entropy.png</code> <strong>(InfoNCE loss, loss.crit: xnce, with reporting.batch-diagnostics.sim-targ-stats: true)</strong></li>
                                                                                <li style="line-height:1.6;">🟩 <code style="color:#218739;">sim_targ_train.png</code> <strong>(reporting.batch-diagnostics.sim-targ-stats or sim-grad-sums: true)</strong></li>
                                                                                <li style="line-height:1.6;">🟩 <code style="color:#218739;">sim_targ_val_{id, ood, comb}.png</code> <strong>(none for a partition with fewer samples than the global eval batch)</strong></li>
                                                                                <li style="line-height:1.6;">🟩 <code style="color:#218739;">unitless_loss_blend.png</code> <strong>(loss.unitless: true over a loss blend, loss.blend.type: loss with 0 &lt; loss.blend.lambda &lt; 1, with reporting.batch-diagnostics.sim-targ-stats: true)</strong></li>
                                                                              </ul>
                                                                            </details>
                                                                          </li>
                                                                        </ul>
                                                                      </details>
                                                                    </li>
                                                                  </ul>
                                                                </details>
                                                              </li>
                                                              <li>
                                                                <details open>
                                                                  <summary style="cursor:pointer;line-height:1.6;"><code>coord_strips/</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine</span></span></summary>
                                                                  <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                    <li>
                                                                      <details open>
                                                                        <summary style="cursor:pointer;line-height:1.6;"><code>agg/</code></summary>
                                                                        <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                          <li style="line-height:1.6;">🟩 <code style="color:#218739;">logscale.png</code></li>
                                                                          <li style="line-height:1.6;">🟩 <code style="color:#218739;">scale.png</code></li>
                                                                          <li style="line-height:1.6;">🟩 <code style="color:#218739;">sim_grad_ent.png</code> <strong>(InfoNCE loss, loss.crit: xnce, with reporting.batch-diagnostics.sim-targ-stats and sim-grad-sums: true)</strong></li>
                                                                        </ul>
                                                                      </details>
                                                                    </li>
                                                                    <li>
                                                                      <details open>
                                                                        <summary style="cursor:pointer;line-height:1.6;"><code>trials/</code></summary>
                                                                        <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                          <li>
                                                                            <details open>
                                                                              <summary style="cursor:pointer;line-height:1.6;"><code>TRIAL_IDX/</code></summary>
                                                                              <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                <li style="line-height:1.6;">🟩 <code style="color:#218739;">logscale.png</code></li>
                                                                                <li style="line-height:1.6;">🟩 <code style="color:#218739;">scale.png</code></li>
                                                                                <li style="line-height:1.6;">🟩 <code style="color:#218739;">sim_grad_ent.png</code> <strong>(InfoNCE loss, loss.crit: xnce, with reporting.batch-diagnostics.sim-targ-stats and sim-grad-sums: true)</strong></li>
                                                                              </ul>
                                                                            </details>
                                                                          </li>
                                                                        </ul>
                                                                      </details>
                                                                    </li>
                                                                  </ul>
                                                                </details>
                                                              </li>
                                                              <li>
                                                                <details open>
                                                                  <summary style="cursor:pointer;line-height:1.6;"><code>logscale/</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine</span></span></summary>
                                                                  <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                    <li>
                                                                      <details open>
                                                                        <summary style="cursor:pointer;line-height:1.6;"><code>agg/</code> <strong>(hpo-coords sweeps both lr.init and loss.logits.scalars.scale.init)</strong></summary>
                                                                        <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                          <li style="line-height:1.6;">🟩 <code style="color:#218739;">convergence.png</code></li>
                                                                        </ul>
                                                                      </details>
                                                                    </li>
                                                                    <li>
                                                                      <details open>
                                                                        <summary style="cursor:pointer;line-height:1.6;"><code>trials/</code> <strong>(hpo-coords sweeps both lr.init and loss.logits.scalars.scale.init)</strong></summary>
                                                                        <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                          <li>
                                                                            <details open>
                                                                              <summary style="cursor:pointer;line-height:1.6;"><code>TRIAL_IDX/</code></summary>
                                                                              <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                <li style="line-height:1.6;">🟩 <code style="color:#218739;">convergence.png</code></li>
                                                                              </ul>
                                                                            </details>
                                                                          </li>
                                                                        </ul>
                                                                      </details>
                                                                    </li>
                                                                    <li style="line-height:1.6;">🟩 <code style="color:#218739;">table.png</code> <strong>(coords not on separate logit scalars)</strong></li>
                                                                  </ul>
                                                                </details>
                                                              </li>
                                                              <li>
                                                                <details open>
                                                                  <summary style="cursor:pointer;line-height:1.6;"><code>performance/</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine</span></span> <strong>(coords X seeds, aggregates)</strong></summary>
                                                                  <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                    <li>
                                                                      <details open>
                                                                        <summary style="cursor:pointer;line-height:1.6;"><code>secondary/</code> <strong>(GROUP: each secondary eval group on under reporting.eval)</strong></summary>
                                                                        <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                          <li style="line-height:1.6;">🟩 <code style="color:#218739;">convergence_GROUP.png</code></li>
                                                                          <li style="line-height:1.6;">🟩 <code style="color:#218739;">scores-hpo2d_VAR1_VAR2_GROUP.png</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen</span></span> <strong>(one per pair of hpo-coords variables with two or more values)</strong></li>
                                                                          <li style="line-height:1.6;">🟩 <code style="color:#218739;">scores_GROUP.png</code></li>
                                                                        </ul>
                                                                      </details>
                                                                    </li>
                                                                    <li style="line-height:1.6;">🟩 <code style="color:#218739;">convergence.png</code></li>
                                                                    <li style="line-height:1.6;">🟩 <code style="color:#218739;">scores-hpo2d_VAR1_VAR2.png</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen</span></span> <strong>(one per pair of hpo-coords variables with two or more values)</strong></li>
                                                                    <li style="line-height:1.6;">🟩 <code style="color:#218739;">scores.png</code></li>
                                                                  </ul>
                                                                </details>
                                                              </li>
                                                              <li>
                                                                <details open>
                                                                  <summary style="cursor:pointer;line-height:1.6;"><code>scale/</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine</span></span></summary>
                                                                  <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                    <li>
                                                                      <details open>
                                                                        <summary style="cursor:pointer;line-height:1.6;"><code>agg/</code> <strong>(hpo-coords sweeps both lr.init and loss.logits.scalars.scale.init)</strong></summary>
                                                                        <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                          <li style="line-height:1.6;">🟩 <code style="color:#218739;">convergence.png</code></li>
                                                                        </ul>
                                                                      </details>
                                                                    </li>
                                                                    <li>
                                                                      <details open>
                                                                        <summary style="cursor:pointer;line-height:1.6;"><code>trials/</code> <strong>(hpo-coords sweeps both lr.init and loss.logits.scalars.scale.init)</strong></summary>
                                                                        <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                          <li>
                                                                            <details open>
                                                                              <summary style="cursor:pointer;line-height:1.6;"><code>TRIAL_IDX/</code></summary>
                                                                              <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                                                <li style="line-height:1.6;">🟩 <code style="color:#218739;">convergence.png</code></li>
                                                                              </ul>
                                                                            </details>
                                                                          </li>
                                                                        </ul>
                                                                      </details>
                                                                    </li>
                                                                    <li style="line-height:1.6;">🟩 <code style="color:#218739;">table.png</code> <strong>(coords not on separate logit scalars)</strong></li>
                                                                  </ul>
                                                                </details>
                                                              </li>
                                                              <li style="line-height:1.6;">🟩 <code style="color:#218739;">{logscale1, logscale2, scale1, scale2}/table.png</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine</span></span> <strong>(coords on separate logit scalars: loss.logits.scalars.shared: false under a loss blend, loss.blend.type: loss with 0 &lt; loss.blend.lambda &lt; 1)</strong></li>
                                                            </ul>
                                                          </details>
                                                        </li>
                                                        <li style="line-height:1.6;">🟩 <code style="color:#218739;">.lock</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine</span></span></li>
                                                      </ul>
                                                    </details>
                                                  </li>
                                                </ul>
                                              </details>
                                            </li>
                                            <li>
                                              <details open>
                                                <summary style="cursor:pointer;line-height:1.6;"><code>dataset_summary/</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine, test</span></span> <strong>(best coord per arm)</strong></summary>
                                                <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                  <li>
                                                    <details open>
                                                      <summary style="cursor:pointer;line-height:1.6;"><code>logscale/</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine</span></span></summary>
                                                      <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                        <li style="line-height:1.6;">🟩 <code style="color:#218739;">table.png</code> <strong>(arms not on separate logit scalars)</strong></li>
                                                      </ul>
                                                    </details>
                                                  </li>
                                                  <li>
                                                    <details open>
                                                      <summary style="cursor:pointer;line-height:1.6;"><code>performance/</code></summary>
                                                      <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                        <li>
                                                          <details open>
                                                            <summary style="cursor:pointer;line-height:1.6;"><code>secondary/</code> <strong>(GROUP: each secondary eval group on under reporting.eval)</strong></summary>
                                                            <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                              <li style="line-height:1.6;">🟩 <code style="color:#218739;">convergence_GROUP.png</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine</span></span></li>
                                                              <li style="line-height:1.6;">🟩 <code style="color:#218739;">scores_GROUP.png</code></li>
                                                            </ul>
                                                          </details>
                                                        </li>
                                                        <li style="line-height:1.6;">🟩 <code style="color:#218739;">convergence.png</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine</span></span></li>
                                                        <li style="line-height:1.6;">🟩 <code style="color:#218739;">scores.png</code></li>
                                                      </ul>
                                                    </details>
                                                  </li>
                                                  <li>
                                                    <details open>
                                                      <summary style="cursor:pointer;line-height:1.6;"><code>scale/</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine</span></span></summary>
                                                      <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                        <li style="line-height:1.6;">🟩 <code style="color:#218739;">table.png</code> <strong>(arms not on separate logit scalars)</strong></li>
                                                      </ul>
                                                    </details>
                                                  </li>
                                                  <li style="line-height:1.6;">🟩 <code style="color:#218739;">{logscale1, logscale2, scale1, scale2}/table.png</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine</span></span> <strong>(arms on separate logit scalars: loss.logits.scalars.shared: false under a loss blend, loss.blend.type: loss with 0 &lt; loss.blend.lambda &lt; 1)</strong></li>
                                                </ul>
                                              </details>
                                            </li>
                                          </ul>
                                        </details>
                                      </li>
                                    </ul>
                                  </details>
                                </li>
                                <li>
                                  <details open>
                                    <summary style="cursor:pointer;line-height:1.6;"><code>phase_summary/</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine, test</span></span></summary>
                                    <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                      <li>
                                        <details open>
                                          <summary style="cursor:pointer;line-height:1.6;"><code>armcoords/</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen</span></span> <strong>(datasets X arms X coords X seeds + aggregates)</strong></summary>
                                          <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                            <li>
                                              <details open>
                                                <summary style="cursor:pointer;line-height:1.6;"><code>secondary/</code> <strong>(GROUP: each secondary eval group on under reporting.eval)</strong></summary>
                                                <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                  <li style="line-height:1.6;">🟩 <code style="color:#218739;">CAMP_STUDY_PHASE-armcoords_GROUP.xlsx</code></li>
                                                </ul>
                                              </details>
                                            </li>
                                            <li style="line-height:1.6;">🟩 <code style="color:#218739;">CAMP_STUDY_PHASE-armcoords.xlsx</code></li>
                                          </ul>
                                        </details>
                                      </li>
                                      <li>
                                        <details open>
                                          <summary style="cursor:pointer;line-height:1.6;"><code>arms/</code> <strong>(datasets X arms X seeds + aggregates)</strong></summary>
                                          <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                            <li>
                                              <details open>
                                                <summary style="cursor:pointer;line-height:1.6;"><code>secondary/</code> <strong>(GROUP: each secondary eval group on under reporting.eval)</strong></summary>
                                                <ul style="list-style:none;margin:0;padding-left:1.15em;">
                                                  <li style="line-height:1.6;">🟩 <code style="color:#218739;">CAMP_STUDY_PHASE-arms_GROUP.xlsx</code></li>
                                                </ul>
                                              </details>
                                            </li>
                                            <li style="line-height:1.6;">🟩 <code style="color:#218739;">CAMP_STUDY_PHASE-arms.xlsx</code></li>
                                          </ul>
                                        </details>
                                      </li>
                                    </ul>
                                  </details>
                                </li>
                                <li style="line-height:1.6;">🟩 <code style="color:#218739;">.lock</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine, trainval</span></span></li>
                                <li style="line-height:1.6;">🟩 <code style="color:#218739;">.report.lock</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine</span></span> <strong>(also trainval when run by the job chain)</strong></li>
                                <li style="line-height:1.6;">🟩 <code style="color:#218739;">phase_manifest.log</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine, trainval</span></span></li>
                                <li style="line-height:1.6;">🟩 <code style="color:#218739;">phase_metadata.json</code></li>
                                <li style="line-height:1.6;">🟩 <code style="color:#218739;">time.pkl</code> <span>🟨 <span style="color:#604900;background-color:#fff1a8;border-radius:3px;padding:0.05em 0.3em;">screen, refine, trainval</span></span></li>
                              </ul>
                            </details>
                          </li>
                        </ul>
                      </details>
                    </li>
                    <li style="line-height:1.6;">🟩 <code style="color:#218739;">.lock</code></li>
                    <li style="line-height:1.6;">🟩 <code style="color:#218739;">study_baseline_config.json</code></li>
                    <li style="line-height:1.6;">🟩 <code style="color:#218739;">study_manifest.log</code></li>
                    <li style="line-height:1.6;">🟩 <code style="color:#218739;">study_metadata.json</code></li>
                  </ul>
                </details>
              </li>
            </ul>
          </details>
        </li>
        <li style="line-height:1.6;">🟩 <code style="color:#218739;">.lock</code></li>
        <li style="line-height:1.6;">🟩 <code style="color:#218739;">camp_baseline_config.json</code></li>
        <li style="line-height:1.6;">🟩 <code style="color:#218739;">camp_manifest.log</code></li>
        <li style="line-height:1.6;">🟩 <code style="color:#218739;">camp_metadata.json</code></li>
      </ul>
    </details>
  </li>
</ul>
</div>
