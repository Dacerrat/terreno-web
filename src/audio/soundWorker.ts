import { cricket, gullAlarm, gullCall, gullLongCall, gullMew, stonechat } from './animalSounds.js';
import type { Sound } from './dsp.js';
import { bayEcho, caveEcho, grinding, rustle, whistle, windAtEars, windOverLand } from './landSounds.js';
import { blow, breaker, coastRoar, dragBack, drip, lap, runUp } from './waterSounds.js';

/** Several of each, so that nothing is heard twice in a row. The first ones are the first to be ready. */
const KITS = {
  roar: [() => coastRoar(61)],
  air: [() => windOverLand(2)],
  ears: [() => windAtEars(1)],
  breakerSmall: [11, 12, 13].map((n) => () => breaker(n, 0.45)),
  breakerMedium: [21, 22, 23].map((n) => () => breaker(n, 0.95)),
  stonesUp: [31, 32, 33].map((n) => () => runUp(n, 1)),
  stonesBack: [41, 42, 43, 44].map((n) => () => dragBack(n)),
  sandUp: [51, 52, 53].map((n) => () => runUp(n, 0)),
  lap: [71, 72, 73, 74].map((n) => () => lap(n)),
  blowSmall: [81, 82, 83].map((n) => () => blow(n, 0.3)),
  blowBig: [91, 92, 93].map((n) => () => blow(n, 1)),
  breakerBig: [101, 102, 103].map((n) => () => breaker(n, 1.7)),
  grass: [111, 112].map((n) => () => rustle(n, 0)),
  leaves: [121, 122].map((n) => () => rustle(n, 1)),
  bay: [() => bayEcho(8)],
  cave: [() => caveEcho(7)],
  gullCall: [131, 132, 133, 134, 135, 136].map((n) => () => gullCall(n)),
  gullLong: [141, 142, 143].map((n) => () => gullLongCall(n)),
  gullMew: [151, 152, 153].map((n) => () => gullMew(n)),
  gullAlarm: [161, 162].map((n) => () => gullAlarm(n)),
  stonechat: [171, 172, 173, 174].map((n) => () => stonechat(n)),
  cricket: [181, 182, 183, 184].map((n) => () => cricket(n)),
  drip: [191, 192, 193, 194, 195].map((n) => () => drip(n)),
  whistle: [() => whistle(3)],
  grinding: [() => grinding(6)],
} satisfies Record<string, (() => Sound)[]>;

export type SoundName = keyof typeof KITS;

export interface SoundReply extends Sound {
  name: SoundName;
}

// Several threads share the work: each knows its turn from its name, "1/2".
const [turn, threads] = self.name.split('/').map(Number);
const post = self.postMessage.bind(self) as (message: SoundReply, transfer: Transferable[]) => void;
let count = 0;
for (const [name, kit] of Object.entries(KITS) as [SoundName, (() => Sound)[]][]) {
  for (const recipe of kit) {
    if (count++ % threads !== turn) continue;
    const { rate, channels } = recipe();
    post({ name, rate, channels }, channels.map((c) => c.buffer));
  }
}
self.close();
