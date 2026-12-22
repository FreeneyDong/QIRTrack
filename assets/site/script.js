const recoveryVideo = document.querySelector('#recovery-video');
const playRecovery = document.querySelector('#play-recovery');
const chapterButtons = document.querySelectorAll('.chapters button');
const firstFrame = 1357;
const framesPerSecond = 30;
let pendingChapter = null;

function seekToChapter(button) {
  const frame = Number(button.dataset.frame);
  recoveryVideo.pause();
  recoveryVideo.currentTime = (frame - firstFrame + 0.25) / framesPerSecond;
  for (const chapter of chapterButtons) {
    chapter.setAttribute('aria-pressed', String(chapter === button));
  }
}

for (const button of chapterButtons) {
  button.addEventListener('click', () => {
    if (recoveryVideo.readyState >= HTMLMediaElement.HAVE_METADATA) {
      seekToChapter(button);
    } else {
      pendingChapter = button;
      recoveryVideo.preload = 'auto';
      if (recoveryVideo.networkState !== HTMLMediaElement.NETWORK_LOADING) recoveryVideo.load();
    }
  });
}

recoveryVideo.addEventListener('loadedmetadata', () => {
  if (pendingChapter) {
    seekToChapter(pendingChapter);
    pendingChapter = null;
  }
});

recoveryVideo.addEventListener('play', () => {
  for (const button of chapterButtons) button.setAttribute('aria-pressed', 'false');
});

playRecovery.addEventListener('click', () => {
  pendingChapter = null;
  recoveryVideo.currentTime = 0;
  recoveryVideo.play().catch(() => {
    // The native controls remain available if a browser blocks the play request.
  });
});

for (const select of document.querySelectorAll('[data-video-rate]')) {
  const video = document.getElementById(select.dataset.videoRate);
  select.addEventListener('change', () => {
    const rate = Number(select.value);
    video.defaultPlaybackRate = rate;
    video.playbackRate = rate;
  });
}

const copyCitation = document.querySelector('#copy-citation');
const citationText = document.querySelector('#project-bibtex');
const copyStatus = document.querySelector('#copy-status');
copyCitation.hidden = false;
copyCitation.addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(citationText.textContent.trim());
    copyStatus.textContent = 'BibTeX copied.';
  } catch {
    const selection = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(citationText);
    selection.removeAllRanges();
    selection.addRange(range);
    copyStatus.textContent = 'BibTeX selected for copying.';
  }
});
