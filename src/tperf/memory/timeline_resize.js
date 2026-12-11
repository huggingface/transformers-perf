window.addEventListener('message', (event) => {
  const frame = document.querySelector('iframe.kernel-timeline');
  if (!frame || event.source !== frame.contentWindow || event.data?.type !== 'tperf:timeline-height') return;
  const height = event.data.height;
  if (Number.isSafeInteger(height) && height > 0 && height <= 100000) {
    frame.style.height = (height + frame.offsetHeight - frame.clientHeight) + 'px';
  }
});
