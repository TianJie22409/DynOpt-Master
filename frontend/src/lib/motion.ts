import type { Transition } from "motion/react";

/**
 * Single calibrated ease-out curve for the entire DynOpt-Master workbench.
 * Zero bouncy springs, zero blur animations, transform & opacity only.
 */
export const EASE_OUT: [number, number, number, number] = [0.22, 1, 0.36, 1];

export const IOS_SPRING_SNAPPY: Transition = {
  duration: 0.16,
  ease: EASE_OUT,
};

export const IOS_SPRING: Transition = {
  duration: 0.22,
  ease: EASE_OUT,
};

export const IOS_SPRING_GENTLE: Transition = {
  duration: 0.28,
  ease: EASE_OUT,
};

export const IOS_POPOVER_INITIAL = {
  opacity: 0,
  scale: 0.98,
  y: 6,
};

export const IOS_POPOVER_ANIMATE = {
  opacity: 1,
  scale: 1,
  y: 0,
};

export const IOS_POPOVER_EXIT = {
  opacity: 0,
  scale: 0.98,
  y: 4,
};

export const IOS_MODAL_INITIAL = {
  opacity: 0,
  scale: 0.98,
  y: 8,
};

export const IOS_MODAL_ANIMATE = {
  opacity: 1,
  scale: 1,
  y: 0,
};

export const IOS_MODAL_EXIT = {
  opacity: 0,
  scale: 0.98,
  y: 6,
};
