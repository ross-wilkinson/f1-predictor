import rawData from './f1Data.json';
import type { F1DatasetPayload } from '../types/f1';

export const f1Data = rawData as unknown as F1DatasetPayload;
