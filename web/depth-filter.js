import * as THREE from 'three';
import {dyno} from './vendor/spark/spark.module.js';

// Row-aligned immutable scores; dragging only changes a GPU uniform.
export class DepthFilter {
  constructor() {
    this.threshold = new dyno.DynoFloat({value:.07});
    this.enabled = new dyno.DynoBool({value:true});
    this.textures = new Map(); this.urls = {};
  }
  configure(info) {
    for (const texture of this.textures.values()) texture.dispose();
    this.textures.clear(); this.urls = info?.scores || {};
    this.enabled.value = true;
    this.threshold.value = info?.threshold ?? .07;
  }
  async attach(mesh, url) {
    if (!this.urls[url] || !mesh.numSplats) return;
    const response = await fetch(this.urls[url]);
    if (!response.ok) throw Error('Unable to load depth edge scores');
    const values = new Float32Array(await response.arrayBuffer());
    if (values.length !== mesh.numSplats) throw Error('Depth scores and Gaussian rows do not match');
    const width = 1024, height = Math.max(1, Math.ceil(values.length / width));
    const data = new Float32Array(width * height); data.set(values);
    const texture = new THREE.DataTexture(data, width, height, THREE.RedFormat, THREE.FloatType);
    texture.internalFormat = 'R32F'; texture.needsUpdate = true;
    this.textures.set(mesh, texture);
    mesh.enableLod = false;
    mesh.objectModifier = new dyno.Dyno({
      inTypes:{gsplat:dyno.Gsplat, scores:'sampler2D', threshold:'float', enabled:'bool'},
      outTypes:{gsplat:dyno.Gsplat},
      inputs:{scores:new dyno.DynoSampler2D({value:texture}), threshold:this.threshold, enabled:this.enabled},
      statements:({inputs, outputs}) => [
        `${outputs.gsplat} = ${inputs.gsplat};`,
        `if (${inputs.enabled}) {`,
        `  int index = ${inputs.gsplat}.index;`,
        `  float score = texelFetch(${inputs.scores}, ivec2(index % 1024, index / 1024), 0).r;`,
        `  if (score > ${inputs.threshold}) { ${outputs.gsplat}.rgba.a = 0.0; ${outputs.gsplat}.flags = 0u; }`,
        `}`,
      ],
    });
    mesh.updateGenerator(); mesh.updateVersion();
  }
  release(mesh) { this.textures.get(mesh)?.dispose(); this.textures.delete(mesh); }
  pick(raycaster, meshes) {
    const hits = [];
    for (const mesh of meshes) {
      const scores = this.textures.get(mesh)?.image.data;
      mesh.updateWorldMatrix(true, false);
      let picker = mesh;
      // Build the visible subset only on double-click, never on slider drag.
      if (this.enabled.value && scores) {
        const indices = new Uint32Array(mesh.numSplats); let count = 0;
        for (let i = 0; i < mesh.numSplats; i++) if (scores[i] <= this.threshold.value) indices[count++] = i;
        if (!count) continue;
        if (count < mesh.numSplats) {
          picker = Object.create(mesh);
          picker.raycastIndices = {indices:indices.subarray(0, count), numSplats:count};
          // Spark's indexed raycast reads lodSplats storage. These indices
          // address original rows, so give only the picker a view of that
          // storage; the rendered mesh and its LOD configuration stay intact.
          for (const key of ['packedSplats', 'extSplats']) if (mesh[key]) {
            picker[key] = Object.create(mesh[key]); picker[key].lodSplats = mesh[key];
          }
        }
      }
      picker.raycast(raycaster, hits);
    }
    hits.sort((a, b) => a.distance - b.distance);
    return hits[0]?.point;
  }
  update(enabled, threshold) {
    this.enabled.value = enabled; this.threshold.value = threshold;
    for (const mesh of this.textures.keys()) mesh.updateVersion();
  }
}
