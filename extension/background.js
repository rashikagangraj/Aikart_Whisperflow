/**
 * aiKart WhisperFlow Extension Service Worker (Manifest V3)
 * Handles alarms, persistent state, and desktop reminder notifications.
 */

chrome.runtime.onInstalled.addListener(() => {
  console.log("aiKart Meeting Assistant Extension Installed.");
});

// Handle scheduled alarms for meeting deadlines and task reminders
chrome.alarms.onAlarm.addListener((alarm) => {
  if (alarm.name.startsWith("aikart-reminder-")) {
    const reminderDataKey = `reminder-${alarm.name}`;
    chrome.storage.local.get([reminderDataKey], (result) => {
      const data = result[reminderDataKey] || {
        title: "Meeting Reminder",
        message: "You have an action item or deadline approaching!"
      };

      chrome.notifications.create({
        type: "basic",
        iconUrl: "icons/icon-128.png",
        title: `🔔 aiKart Reminder: ${data.title}`,
        message: data.message || "Task deadline is approaching.",
        priority: 2
      });

      // Clean up storage
      chrome.storage.local.remove([reminderDataKey]);
    });
  }
});
