// Landing page: mobile navigation toggle.
(function () {
  var toggle = document.getElementById("navToggle");
  var mobileNav = document.getElementById("mobileNav");
  if (!toggle || !mobileNav) return;
  toggle.addEventListener("click", function () {
    mobileNav.classList.toggle("hidden");
  });
  mobileNav.querySelectorAll("a").forEach(function (a) {
    a.addEventListener("click", function () {
      mobileNav.classList.add("hidden");
    });
  });
})();
