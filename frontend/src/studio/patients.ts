// Synthetic patients from the seeded demo database (default anchor 2026-11-16);
// the seed reserves them and guarantees each a booked appointment at least 7 days after the anchor.
export const STUDIO_PATIENTS = {
  p_0097: { firstName: "Miguel", lastName1: "Núñez", lastName2: "Pérez", dob: "1977-05-06" },
  p_0181: { firstName: "Isabel", lastName1: "Ramírez", lastName2: "Jiménez", dob: "1984-06-20" },
  p_0042: { firstName: "Yolanda", lastName1: "Calvo", lastName2: "Suárez", dob: "2001-11-14" },
  p_0157: { firstName: "Carlos", lastName1: "Hernández", lastName2: "Martín", dob: "1997-10-12" },
} as const;