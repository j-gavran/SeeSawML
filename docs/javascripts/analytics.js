window.goatcounter = {
  endpoint: "https://jgavrano.goatcounter.com/count",
  no_onload: true,
};

(function () {
  var loaded = false;
  var pending = [];

  var s = document.createElement("script");
  s.async = true;
  s.src = "https://gc.zgo.at/count.js";
  s.addEventListener("load", function () {
    loaded = true;
    while (pending.length) {
      window.goatcounter.count(pending.shift());
    }
  });
  document.head.appendChild(s);

  function send(payload) {
    if (loaded && window.goatcounter && window.goatcounter.count) {
      window.goatcounter.count(payload);
    } else {
      pending.push(payload);
    }
  }

  function recordPageview() {
    send({ path: location.pathname + location.search + location.hash });
  }

  function recordEvent(name) {
    send({ path: name, event: true });
  }

  if (typeof window.document$ !== "undefined" && window.document$.subscribe) {
    window.document$.subscribe(function () {
      recordPageview();
    });
  } else {
    recordPageview();
  }

  document.addEventListener("click", function (e) {
    var t = e.target;
    if (!t || !t.closest) return;

    if (t.closest("[data-clipboard-target], [data-clipboard-text]")) {
      recordEvent("copy-code");
      return;
    }

    var link = t.closest("a[href]");
    if (link && link.href) {
      try {
        var url = new URL(link.href, location.href);
        if (url.host && url.host !== location.host) {
          recordEvent("outbound: " + url.host + url.pathname);
        }
      } catch (_) {
        return;
      }
    }
  }, true);
})();
