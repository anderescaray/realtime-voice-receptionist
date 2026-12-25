export function mountChallenge(
  element: HTMLElement,
  language: string,
  onToken: (token: string | null) => void,
  onFailure: () => void,
): () => void;
