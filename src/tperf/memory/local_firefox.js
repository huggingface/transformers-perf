// When serving a report locally, the report can read its own captures. Hand them
// to the viewer so it never needs cross-origin access to the user's localhost.
for (const link of document.querySelectorAll('a[data-firefox-file]')) {
  const file = new URL(link.dataset.firefoxFile, document.baseURI);
  if (!['http:', 'https:'].includes(location.protocol) || file.origin !== location.origin) continue;
  link.addEventListener('click', (event) => {
    event.preventDefault();
    const origin = 'https://profiler.firefox.com';
    const viewer = window.open(origin + '/from-post-message/' + link.dataset.view + '/', '_blank');
    if (!viewer) return;
    const stop = () => {
      clearInterval(retry);
      window.removeEventListener('message', ready);
    };
    const ready = async (event) => {
      if (event.origin !== origin || event.source !== viewer || event.data?.name !== 'ready:response') return;
      stop();
      try {
        const response = await fetch(file);
        if (!response.ok) throw new Error('HTTP ' + response.status);
        const blob = await response.blob();
        const header = new Uint8Array(await blob.slice(0, 2).arrayBuffer());
        const text =
          header[0] === 31 && header[1] === 139
            ? await new Response(blob.stream().pipeThrough(new DecompressionStream('gzip'))).text()
            : await blob.text();
        viewer.postMessage({ name: 'inject-profile', profile: JSON.parse(text) }, origin);
      } catch {
        viewer.close();
        link.insertAdjacentText('afterend', ' Open the downloaded capture in Firefox Profiler.');
      }
    };
    const deadline = Date.now() + 60000;
    const retry = setInterval(() => {
      if (viewer.closed || Date.now() > deadline) {
        stop();
        return;
      }
      viewer.postMessage({ name: 'ready:request' }, origin);
    }, 250);
    window.addEventListener('message', ready);
  });
}
