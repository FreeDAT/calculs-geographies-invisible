/*
 * Collecte des fichiers de l'Insee depuis la console d'un navigateur ouvert sur www.insee.fr.
 * Le fichier compressé est lu en mémoire ; seules les lignes de Marseille sont gardées.
 * Linda Ben Rais (2026).
 *
 * Exemple :
 *   await liens(8682393)                                    // adresses des fichiers de la page
 *   const t = await lireZip(adresse, n => /iris\.csv$/i.test(n), l => /(^|;)"?132(0[1-9]|1[0-6])/.test(l));
 *   enregistrer(t, "caf_2024_iris.csv");
 */

/** Adresses des fichiers proposés sur une page de statistiques. */
async function liens(id) {
  const d = new DOMParser().parseFromString(await (await fetch(`/fr/statistiques/${id}`)).text(), "text/html");
  return [...d.querySelectorAll("a[href*='/fichier/']")].map(a => new URL(a.getAttribute("href"), location.origin).href);
}

/** Lit dans une archive zip le premier fichier retenu par choix(nom) ; garde l'en-tête et les lignes retenues par garder(ligne). */
async function lireZip(adresse, choix, garder) {
  const o = new Uint8Array(await (await fetch(adresse)).arrayBuffer()), v = new DataView(o.buffer);
  let f = o.length - 22; while (v.getUint32(f, true) !== 0x06054b50) f--;                 // fin du répertoire central
  let p = v.getUint32(f + 16, true); const n = v.getUint16(f + 10, true);
  for (let i = 0; i < n; i++) {
    const methode = v.getUint16(p + 10, true), taille = v.getUint32(p + 20, true), ln = v.getUint16(p + 28, true), le = v.getUint16(p + 30, true), lc = v.getUint16(p + 32, true), loc = v.getUint32(p + 42, true);
    const nom = new TextDecoder().decode(o.subarray(p + 46, p + 46 + ln)); p += 46 + ln + le + lc;
    if (!choix(nom)) continue;
    const deb = loc + 30 + v.getUint16(loc + 26, true) + v.getUint16(loc + 28, true); let flux = new Blob([o.subarray(deb, deb + taille)]).stream();
    if (methode === 8) flux = flux.pipeThrough(new DecompressionStream("deflate-raw"));
    const lecteur = flux.pipeThrough(new TextDecoderStream()).getReader(), sortie = []; let reste = "", entete = true;
    for (;;) {
      const { done, value } = await lecteur.read(); const l = (reste + (value || "")).split(/\r?\n/); reste = done ? "" : l.pop();
      for (const x of l) if (x && (entete || garder(x))) { sortie.push(x); entete = false; }
      if (done) return sortie.join("\n") + "\n";
    }
  }
  throw new Error("Aucun fichier retenu dans l'archive");
}

/** Enregistre un texte dans un fichier. */
function enregistrer(texte, nom) {
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([texte], { type: "text/csv" })); a.download = nom; a.click();
}
