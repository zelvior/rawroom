import assert from 'node:assert/strict';
import { createServer } from 'vite';

const server = await createServer({
  server: { middlewareMode: true },
  appType: 'custom',
  logLevel: 'silent',
});

try {
  const { MODELS } = await server.ssrLoadModule('/src/engine/models.config.ts');
  const { PHOTO_PRESETS, getPhotoPreset } = await server.ssrLoadModule('/src/engine/photoPresets.ts');
  const { serializePipeline, parsePipelinePreset } = await server.ssrLoadModule('/src/engine/pipeline.ts');
  const { resizeChw, rgbaFromChw } = await server.ssrLoadModule('/src/engine/tensor.ts');
  const { decodeYuNet } = await server.ssrLoadModule('/src/engine/yunet.ts');

  assert.equal(MODELS.length, 6);
  assert.equal(new Set(MODELS.map((model) => model.id)).size, MODELS.length);
  for (const model of MODELS) {
    assert.match(model.url, /^https:\/\//, `${model.id} has an on-demand URL`);
    assert.match(model.checksum, /^[a-f0-9]{64}$/, `${model.id} has a SHA-256 digest`);
    assert.ok(model.inputSize > 0, `${model.id} has a fixed input size`);
  }
  assert.equal(MODELS.find((model) => model.id === 'face-detector').inputRange, '0..255');
  assert.equal(MODELS.find((model) => model.id === 'face-detector').detectorFormat, 'yunet');

  assert.equal(PHOTO_PRESETS.length, 4);
  assert.equal(new Set(PHOTO_PRESETS.map((preset) => preset.id)).size, PHOTO_PRESETS.length);
  for (const preset of PHOTO_PRESETS) {
    assert.equal(getPhotoPreset(preset.id), preset);
    assert.ok(preset.operations.length > 0);
    assert.equal(new Set(preset.operations.map((operation) => operation.id)).size, preset.operations.length);
    const restored = parsePipelinePreset(serializePipeline(preset.operations, preset.name), preset.name);
    assert.deepEqual(restored.operations, preset.operations, `${preset.id} round trip`);
  }
  assert.equal(getPhotoPreset('missing'), undefined);

  const resized = resizeChw(new Float32Array([0, 1, 2, 3, 4, 5]), 2, 1, 4, 1);
  assert.equal(resized.length, 12);
  assert.deepEqual(Array.from(resized.slice(0, 4)), [0, 0.25, 0.75, 1]);
  assert.throws(() => resizeChw(new Float32Array(3), 0, 1, 2, 2), /positive/);
  assert.deepEqual(Array.from(rgbaFromChw(new Float32Array([-1, 0, 1]), 1, 1, '-1..1')), [0, 128, 255, 255]);
  assert.deepEqual(Array.from(rgbaFromChw(new Float32Array([0, 0.5, 1]), 1, 1, '0..1')), [0, 128, 255, 255]);
  assert.deepEqual(Array.from(rgbaFromChw(new Float32Array([0, 128, 255]), 1, 1, '0..255')), [0, 128, 255, 255]);

  const outputs = [];
  for (const [stride, rows, columns] of [[8, 1600, 1], [16, 400, 1], [32, 100, 1]]) {
    outputs.push({ name: `cls_${stride}`, data: new Float32Array(rows * columns), rows, columns });
    outputs.push({ name: `obj_${stride}`, data: new Float32Array(rows * columns), rows, columns });
    outputs.push({ name: `bbox_${stride}`, data: new Float32Array(rows * 4), rows, columns: 4 });
  }
  const cls8 = outputs.find((tensor) => tensor.name === 'cls_8');
  const obj8 = outputs.find((tensor) => tensor.name === 'obj_8');
  const bbox8 = outputs.find((tensor) => tensor.name === 'bbox_8');
  cls8.data[0] = 1;
  obj8.data[0] = 1;
  bbox8.data.set([2.5, 2.5, Math.log(4), Math.log(4)], 0);
  const faces = decodeYuNet(outputs, 320, 320);
  assert.equal(faces.length, 1);
  assert.ok(Math.abs(faces[0].x - 0.0125) < 1e-6);
  assert.ok(Math.abs(faces[0].y - 0.0125) < 1e-6);
  assert.ok(Math.abs(faces[0].width - 0.1) < 1e-6);
  assert.ok(Math.abs(faces[0].height - 0.1) < 1e-6);
  assert.throws(() => decodeYuNet(outputs.slice(1), 320, 320), /missing/);

  console.log('Engine regression tests passed: models, presets, tensor conversion, YuNet decoding.');
} finally {
  await server.close();
}
